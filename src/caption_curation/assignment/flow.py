"""Exact convex min-cost flow assignment with a reuse penalty.

Every caption sends one unit to one of its candidate images. With ``n_j`` the number of captions on
image j the objective is

    sum_i (1 - s_i,chosen) + w * sum_j n_j ln n_j

and every caption gets exactly one image. The convex reuse term is exact as a min-cost flow: the
k-th use of image j costs w * (k ln k - (k-1) ln(k-1)). The integer problem on costs quantized by
``cost_scale`` is solved exactly. Equal-cost choices take the lower candidate rank through a
``rank_tie_break`` per rank (like SynC's first maximum); reported objectives exclude it.

Since sum_j n_j ln n_j = N ln N - N H(p) with p_j = n_j / N, the penalty maximizes the entropy of
the image-use distribution, i.e. the effective number of images exp(H). w = 0 is SynC's independent
argmax with every caption kept.

This module is the kernel: ``place`` and ``certify`` work on plain arrays and ``objective`` reports
the parts of the cost. ``masked_flow.MaskedFlow`` builds the arc arrays and the integer costs of a
candidate graph once and solves any reuse weight over them.

The solver (``place``) takes shortest augmenting paths. Every caption takes one of its candidate
images (integer cost c_ia) or, when it has an exit, leaves at cost e_i; the k-th use of an image
costs m_k (non-decreasing). Captions are placed one at a time: a Dijkstra search from the caption
finds the cheapest way to absorb it (a new use of some image, or an exit), moves the captions along
that path, and only what the search visited changes. The search stops as soon as nothing cheaper can
be reached, so almost every caption costs a very small search. Duals u_i per caption and v_a >= 0
per image are kept so that

    c_ia + v_a - u_i >= 0 for every arc, = 0 on the chosen arc,
    m_{n_a} <= v_a <= m_{n_a + 1} for every image with n_a uses,
    u_i <= e_i, = e_i for a caption that left.

These are the complementary slackness conditions of the linear program of the flow, so an assignment
that meets them is optimal. ``certify`` checks them on the final arrays, independently of the
search, on every solve. An arc dearer than the caption's exit may be left out of the arrays: c_ia >
e_i >= u_i and v_a >= 0 already give it a positive reduced cost, so it can never be used and the
proof still holds. Optimal assignments of equal cost are equally valid; which one comes out depends
on the order of placement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numba import njit

INT64_HEADROOM = 8  # the integer costs times the path length must stay below int64 max / 8
# The integer problem of every flow: the cost of a pair is (1 - score) + RANK_TIE_BREAK * rank,
# quantized to COST_SCALE units per unit of cost. Equal scores take the lower candidate rank (like
# SynC's first maximum). Constants of the method: they are part of what a stored flow product was
# made with, and the stage identities name them.
RANK_TIE_BREAK = 1e-8
COST_SCALE = 1_000_000_000


def reuse_marginals(slots: np.ndarray) -> np.ndarray:
    """Marginal cost of the k-th use of an image under n ln n: k ln k - (k-1) ln(k-1)."""
    slots = np.asarray(slots, dtype=np.float64)
    previous = slots - 1
    return slots * np.log(slots) - previous * np.log(np.maximum(previous, 1))


LEFT = -2  # ``chosen`` of a caption that took its exit
_INF = np.iinfo(np.int64).max // 4


class Placement(NamedTuple):
    chosen: np.ndarray  # arc index per caption, or LEFT
    u: np.ndarray  # caption duals
    v: np.ndarray  # image prices
    load: np.ndarray  # uses per image
    arcs_scanned: int
    images_settled: int
    largest_search: int  # images settled by the largest single search


@njit(cache=True, nogil=True)
def _push(heap_d, heap_a, size, d, a):
    i = size
    while i > 0:
        parent = (i - 1) >> 1
        if heap_d[parent] <= d:
            break
        heap_d[i] = heap_d[parent]
        heap_a[i] = heap_a[parent]
        i = parent
    heap_d[i] = d
    heap_a[i] = a


@njit(cache=True, nogil=True)
def _drop_root(heap_d, heap_a, size):
    """Removes the root of a heap of ``size`` items."""
    size -= 1
    d, a = heap_d[size], heap_a[size]
    i = 0
    while True:
        child = 2 * i + 1
        if child >= size:
            break
        if child + 1 < size and heap_d[child + 1] < heap_d[child]:
            child += 1
        if heap_d[child] >= d:
            break
        heap_d[i] = heap_d[child]
        heap_a[i] = heap_a[child]
        i = child
    heap_d[i] = d
    heap_a[i] = a


@njit(cache=True, nogil=True)
def _place(start, arc_image, arc_cost, slot, image_count, has_exit, exit_cost):
    n = len(start) - 1
    chosen = np.full(n, -1, dtype=np.int64)
    u = np.zeros(n, dtype=np.int64)
    v = np.zeros(image_count, dtype=np.int64)
    load = np.zeros(image_count, dtype=np.int64)
    head = np.full(image_count, -1, dtype=np.int64)  # the captions on an image, doubly linked
    after = np.full(n, -1, dtype=np.int64)
    before = np.full(n, -1, dtype=np.int64)
    on_image = np.full(n, -1, dtype=np.int64)
    dist = np.full(image_count, _INF, dtype=np.int64)
    done = np.zeros(image_count, dtype=np.bool_)
    from_caption = np.zeros(image_count, dtype=np.int64)
    from_arc = np.zeros(image_count, dtype=np.int64)
    touched = np.zeros(image_count, dtype=np.int64)
    settled = np.zeros(image_count, dtype=np.int64)
    seen = np.zeros(n, dtype=np.int64)  # captions the search reached, in order; the root first
    seen_dist = np.zeros(n, dtype=np.int64)
    capacity = 1 << 16
    heap_d = np.zeros(capacity, dtype=np.int64)
    heap_a = np.zeros(capacity, dtype=np.int64)
    scanned = total_settled = largest = 0
    for root in range(n):
        lowest = _INF
        for arc in range(start[root], start[root + 1]):
            lowest = min(lowest, arc_cost[arc] + v[arc_image[arc]])
        u[root] = min(lowest, exit_cost[root]) if has_exit else lowest
        best = _INF
        end_image = end_caption = -1
        if has_exit:
            best = exit_cost[root] - u[root]
            end_caption = root
        seen[0] = root
        seen_dist[0] = 0
        n_seen, scan_next, n_touched, n_settled, size = 1, 0, 0, 0, 0
        while True:
            while scan_next < n_seen:  # relax the arcs of every caption reached so far
                i = seen[scan_next]
                base = seen_dist[scan_next] - u[i]
                scan_next += 1
                for arc in range(start[i], start[i + 1]):
                    b = arc_image[arc]
                    if done[b]:
                        continue
                    scanned += 1
                    nd = base + arc_cost[arc] + v[b]
                    if nd >= best or nd >= dist[b]:
                        continue
                    if dist[b] == _INF:
                        touched[n_touched] = b
                        n_touched += 1
                    dist[b] = nd
                    from_caption[b] = i
                    from_arc[b] = arc
                    end = nd + slot[load[b]] - v[b]
                    if end < best:
                        best, end_image, end_caption = end, b, -1
                    if size == capacity:
                        heap_d = np.concatenate((heap_d, np.zeros(capacity, dtype=np.int64)))
                        heap_a = np.concatenate((heap_a, np.zeros(capacity, dtype=np.int64)))
                        capacity *= 2
                    _push(heap_d, heap_a, size, nd, b)
                    size += 1
            settled_one = False  # settle the nearest image still below the best way out
            while size > 0:
                top_d, top_a = heap_d[0], heap_a[0]
                if top_d >= best:
                    size = 0
                    break
                _drop_root(heap_d, heap_a, size)
                size -= 1
                if done[top_a] or top_d > dist[top_a]:
                    continue
                done[top_a] = True
                settled[n_settled] = top_a
                n_settled += 1
                member = head[top_a]
                while member >= 0:
                    seen[n_seen] = member
                    seen_dist[n_seen] = top_d
                    n_seen += 1
                    if has_exit and top_d + exit_cost[member] - u[member] < best:
                        best = top_d + exit_cost[member] - u[member]
                        end_image, end_caption = -1, member
                    member = after[member]
                settled_one = True
                break
            if not settled_one:
                break
        if best >= _INF:  # a caption with no arc and no exit
            return chosen, u, v, load, scanned, total_settled, largest, root + 1
        total_settled += n_settled
        largest = max(largest, n_settled)
        for k in range(n_settled):
            a = settled[k]
            v[a] += best - dist[a]
        for k in range(n_seen):
            u[seen[k]] += best - seen_dist[k]
        # move the captions along the path, from its end back to the root
        b = -1
        if end_caption >= 0:
            x = end_caption
            chosen[x] = LEFT
            if x != root:
                b = on_image[x]
                if before[x] >= 0:
                    after[before[x]] = after[x]
                else:
                    head[b] = after[x]
                if after[x] >= 0:
                    before[after[x]] = before[x]
                on_image[x] = -1
        else:
            b = end_image
            load[b] += 1
        while b >= 0:
            p = from_caption[b]
            old = on_image[p]
            if old >= 0:
                if before[p] >= 0:
                    after[before[p]] = after[p]
                else:
                    head[old] = after[p]
                if after[p] >= 0:
                    before[after[p]] = before[p]
            on_image[p] = b
            chosen[p] = from_arc[b]
            before[p] = -1
            after[p] = head[b]
            if head[b] >= 0:
                before[head[b]] = p
            head[b] = p
            b = old
        for k in range(n_touched):
            a = touched[k]
            dist[a] = _INF
            done[a] = False
    return chosen, u, v, load, scanned, total_settled, largest, 0


def place(
    start: np.ndarray,
    arc_image: np.ndarray,
    arc_cost: np.ndarray,
    slot: np.ndarray,
    image_count: int,
    exit_cost: np.ndarray | None = None,
) -> Placement:
    """The optimal assignment. The arcs of caption i are ``start[i]:start[i + 1]``; ``slot[k]`` is
    m_{k+1} and needs one entry more than the largest in-degree; ``exit_cost`` is e_i per caption.
    """
    n = len(start) - 1
    has_exit = exit_cost is not None
    exits = np.zeros(n, dtype=np.int64) if exit_cost is None else exit_cost.astype(np.int64)
    *arrays, scanned, settled, largest, status = _place(
        start.astype(np.int64),
        arc_image.astype(np.int64),
        arc_cost.astype(np.int64),
        slot.astype(np.int64),
        image_count,
        has_exit,
        exits,
    )
    if status:
        raise ValueError(f"Caption {status - 1} has no candidate and no exit")
    return Placement(*arrays, int(scanned), int(settled), int(largest))


def certify(
    start: np.ndarray,
    arc_image: np.ndarray,
    arc_cost: np.ndarray,
    slot: np.ndarray,
    placement: Placement,
    exit_cost: np.ndarray | None = None,
) -> dict:
    """The optimality conditions of the module docstring, checked on the final arrays."""
    chosen, u, v, load = placement.chosen, placement.u, placement.v, placement.load
    n = len(start) - 1
    arc_row = np.repeat(np.arange(n), np.diff(start))
    reduced = arc_cost + v[arc_image] - u[arc_row]
    kept = np.flatnonzero(chosen >= 0)
    arcs = chosen[kept]
    left = chosen == LEFT
    lower = np.concatenate(([-1], slot))[load]  # m_0 does not exist: no bound below a price >= 0
    checks = {
        "every_caption_placed": bool((chosen != -1).all()),
        "chosen_arcs_belong_to_their_captions": bool((arc_row[arcs] == kept).all()),
        "every_arc_nonnegative": bool(reduced.size == 0 or reduced.min() >= 0),
        "chosen_arcs_tight": bool((reduced[arcs] == 0).all()),
        "loads_match_the_assignment": bool(
            (np.bincount(arc_image[arcs], minlength=len(load)) == load).all()
        ),
        "prices_nonnegative": bool((v >= 0).all()),
        "prices_between_uses": bool(((v >= lower) & (v <= slot[load])).all()),
    }
    if exit_cost is None:
        checks["nobody_left"] = not left.any()
    else:
        checks["duals_within_the_exit"] = bool((u <= exit_cost).all())
        checks["left_at_the_exit_price"] = bool((u[left] == exit_cost[left]).all())
    checks["certified"] = all(checks.values())
    return checks


@dataclass(frozen=True)
class FlowResult:
    ranks: np.ndarray  # chosen candidate rank per caption
    image_rows: np.ndarray  # chosen image row per caption
    scores: np.ndarray  # chosen round-trip score
    diagnostics: dict = field(default_factory=dict)


def objective(chosen_scores: np.ndarray, counts: np.ndarray, reuse_weight: float) -> dict:
    """Objective parts of a hard assignment (pair cost, n ln n reuse term), without tie-break."""
    used = counts[counts > 0].astype(np.float64)
    pair_cost = float(np.sum(1.0 - chosen_scores))
    reuse = float(np.sum(used * np.log(used)))
    return {
        "pair_cost": pair_cost,
        "reuse_term": reuse,
        "objective": pair_cost + reuse_weight * reuse,
    }


def independent_argmax(candidates: np.ndarray, scores: np.ndarray) -> FlowResult:
    """SynC's independent choice with every caption kept (first maximum on ties)."""
    ranks = np.argmax(np.asarray(scores), axis=1).astype(np.int64)
    rows = np.arange(len(ranks))
    return FlowResult(
        ranks,
        np.asarray(candidates)[rows, ranks].astype(np.int64),
        np.asarray(scores, dtype=np.float64)[rows, ranks],
        {"solver": "argmax"},
    )
