"""The exact convex flow over the allowed candidates, with an optional exit.

``MaskedFlow`` is the one class that builds the flow of ``assignment.flow`` for a candidate graph:
stage 02 allows every candidate and has no exit, stage 04 allows the candidates marked ``allowed``
(a score at or above the minimum score, no picture drawn from the caption's own text, nothing an
earlier pass gave) and gives every caption an exit. The cost of a pair is ``(1 - score) +
rank_tie_break * rank`` quantized by ``cost_scale``, the k-th use of an image costs
``w * (k ln k - (k - 1) ln (k - 1))``, and the solver is the certified shortest-augmenting-path
``place``.

With an exit every caption has one of price ``exit_cost``. The price only has to exceed every pair
cost plus every use price: then moving a caption that has an allowed candidate onto it would always
lower the cost (it is a new use of that image and nothing else changes), so an optimal flow leaves
a caption exactly when it has no allowed candidate. ``solve`` checks that bound on its integer
costs. A candidate that is not allowed is not in the graph at all, which is the same flow as
pricing it above the exit and removing it afterwards. With ``exit_cost=None`` there is no exit and
every caption must have an allowed candidate.

The trade-off statistics of a solve (``solve_point``) are those of
``weight.assignment_statistics`` over the captions that stayed, with the loss measured against the
caption's best *allowed* candidate, so ``weight.search_weight`` finds the Kneedle weight on this
graph.
"""

from __future__ import annotations

import time

import numpy as np

from ..utils.integrity import require
from .flow import (
    COST_SCALE,
    INT64_HEADROOM,
    RANK_TIE_BREAK,
    FlowResult,
    certify,
    objective,
    place,
    reuse_marginals,
)
from .knee import SOLVER_FIELDS, TradeoffPoint, assignment_statistics


class MaskedFlow:
    """A candidate graph restricted to ``allowed`` candidates, ready to be solved for any weight.

    ``candidates`` and ``score`` are ``[captions, K]`` (image rows, -1 = none; round-trip scores);
    ``allowed`` is the ``[captions, K]`` boolean mask of the arcs that exist. ``solve(w)`` gives the
    chosen rank and image per caption (-1 = the caption left) as a ``FlowResult``; the score of a
    caption that left is NaN.
    """

    def __init__(
        self,
        candidates: np.ndarray,
        score: np.ndarray,
        allowed: np.ndarray,
        image_count: int,
        *,
        exit_cost: float | None,
        rank_tie_break: float = RANK_TIE_BREAK,
        cost_scale: int = COST_SCALE,
    ) -> None:
        candidates = np.asarray(candidates, dtype=np.int64)
        score = np.asarray(score, dtype=np.float64)
        allowed = np.asarray(allowed, dtype=bool)
        require(
            candidates.ndim == 2 and len(candidates) > 0,
            "Candidates must be a nonempty [captions, K] matrix",
            repair="Check the candidate graph",
        )
        require(
            score.shape == candidates.shape == allowed.shape,
            "Candidates, scores and the allowed mask must have one shape",
            repair="Check the candidate graph",
        )
        require(
            int(candidates.max()) < image_count,
            "A candidate image row exceeds the pool",
            repair="Check the candidate graph",
        )
        require(
            rank_tie_break == 0 or rank_tie_break * cost_scale >= 1,
            "rank_tie_break must be 0 or at least one integer cost unit",
            repair="Raise it or the cost scale",
        )
        allowed = allowed & (candidates >= 0)
        ordered = np.sort(np.where(allowed, candidates, image_count), axis=1)
        require(
            not np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] < image_count)),
            "A caption lists the same allowed image twice",
            repair="Check the candidate graph",
        )
        rows, ranks = np.nonzero(allowed)
        require(
            bool(np.isfinite(score[rows, ranks]).all()),
            "Scores of allowed candidates must be finite",
            repair="Recompute the round-trip scores",
        )
        n = len(candidates)
        has_arc = allowed.any(axis=1)
        require(
            exit_cost is not None or bool(has_arc.all()),
            "Without an exit every caption needs an allowed candidate",
            repair="Give the flow an exit price or allow more candidates",
        )
        self.captions, self.image_count, self.cost_scale = n, image_count, cost_scale
        self.arc_start = np.searchsorted(rows, np.arange(n + 1)).astype(np.int64)
        self.arc_rank = ranks.astype(np.int64)
        self.arc_image = candidates[rows, ranks]
        edge_costs = (1.0 - score[rows, ranks]) + rank_tie_break * ranks
        integers = np.rint(edge_costs * cost_scale)
        self.arc_cost = integers.astype(np.int64)
        self._arc_largest = float(np.abs(integers).max(initial=0.0))
        self._arc_quantization = float(np.abs(integers / cost_scale - edge_costs).max(initial=0.0))
        self._score = score
        self._exit = (
            None if exit_cost is None else np.full(n, int(round(exit_cost * cost_scale)), np.int64)  # noqa: RUF046
        )
        self.max_in_degree = int(np.bincount(self.arc_image, minlength=image_count).max(initial=0))
        # the caption's best allowed candidate (-inf: it has none and leaves)
        self.best_scores = np.where(allowed, score, -np.inf).max(axis=1)

    def _use_costs(self, weight: float) -> tuple[np.ndarray, float]:
        """The integer use costs m_1 .. m_(max in-degree + 1) and their quantization error."""
        marginals = reuse_marginals(np.arange(1, self.max_in_degree + 2))
        costs = weight * marginals if weight else np.zeros(len(marginals))
        integers = np.rint(costs * self.cost_scale)
        exit_price = 0 if self._exit is None else int(self._exit[0])
        largest = max(self._arc_largest, float(integers.max(initial=0.0)), float(exit_price))
        nodes = self.captions + self.image_count + 1
        require(
            largest * (self.captions + nodes) < np.iinfo(np.int64).max // INT64_HEADROOM,
            "Flow cost range exceeds safe int64 arithmetic",
            repair="Lower COST_SCALE (assignment/flow.py) or EXIT_COST (pairing/passes.py)",
        )
        require(
            self._exit is None or exit_price > self._arc_largest + float(integers.max(initial=0.0)),
            "The exit price must exceed every pair cost plus every use price, or a caption with "
            "an allowed candidate may leave",
            repair="Raise EXIT_COST (pairing/passes.py)",
        )
        quantization = max(
            self._arc_quantization, float(np.abs(integers / self.cost_scale - costs).max())
        )
        return integers.astype(np.int64), quantization

    def solve(self, weight: float) -> FlowResult:
        started = time.perf_counter()
        slot, quantization = self._use_costs(weight)
        built = time.perf_counter()
        placement = place(
            self.arc_start, self.arc_image, self.arc_cost, slot, self.image_count, self._exit
        )
        placed = time.perf_counter()
        proof = certify(self.arc_start, self.arc_image, self.arc_cost, slot, placement, self._exit)
        require(
            proof["certified"],
            f"The masked flow failed its optimality conditions at w={weight}: {proof}",
            repair="Report this as a bug",
        )
        arcs = placement.chosen
        kept = np.flatnonzero(arcs >= 0)
        ranks = np.full(self.captions, -1, dtype=np.int64)
        images = np.full(self.captions, -1, dtype=np.int64)
        scores = np.full(self.captions, np.nan, dtype=np.float64)
        ranks[kept] = self.arc_rank[arcs[kept]]
        images[kept] = self.arc_image[arcs[kept]]
        scores[kept] = self._score[kept, ranks[kept]]
        counts = np.bincount(images[kept], minlength=self.image_count)
        left = self.captions - len(kept)
        use_cost = int(np.concatenate(([0], np.cumsum(slot)))[counts].sum())
        exit_price = 0 if self._exit is None else int(self._exit[0])
        diagnostics = {
            "solver": "shortest_path" if self._exit is None else "shortest_path_masked",
            "certified": True,
            "arcs": len(self.arc_image),
            "nodes": self.captions + self.image_count + 1,
            "captions": self.captions,
            "kept": len(kept),
            "left": int(left),
            "cost_scale": self.cost_scale,
            "maximum_quantization_error": quantization,
            "optimality_gap_bound": 2 * self.captions * quantization,
            "integer_objective": int(
                self.arc_cost[arcs[kept]].sum() + use_cost + left * exit_price
            ),
            "arcs_scanned": placement.arcs_scanned,
            "images_settled": placement.images_settled,
            "largest_search": placement.largest_search,
            "build_seconds": built - started,
            "solve_seconds": placed - built,
            **objective(scores[kept], counts, weight),
        }
        return FlowResult(ranks, images, scores, diagnostics)

    def solve_point(self, weight: float) -> tuple[TradeoffPoint, FlowResult]:
        """One weight's flow and its trade-off statistics over the captions that stayed."""
        result = self.solve(weight)
        kept = np.flatnonzero(result.ranks >= 0)
        require(
            len(kept) > 0,
            "No caption has an allowed candidate",
            repair="Lower the minimum score or allow more candidates",
        )
        statistics = assignment_statistics(
            result.image_rows[kept],
            result.scores[kept],
            self.best_scores[kept],
            self.image_count,
        )
        statistics["kept"] = len(kept)
        statistics["left"] = int(self.captions - len(kept))
        statistics["solver"] = {key: result.diagnostics[key] for key in SOLVER_FIELDS}
        return TradeoffPoint(float(weight), statistics), result
