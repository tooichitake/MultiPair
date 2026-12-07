"""The reuse-penalized convex flow, the knee rule and the pair records."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from caption_curation.assignment.flow import (
    LEFT,
    Placement,
    certify,
    independent_argmax,
    objective,
    place,
    reuse_marginals,
)
from caption_curation.assignment.knee import assignment_statistics
from caption_curation.utils.integrity import IntegrityError
from fakes.flow_graph import crowded, plain_flow


def solve(candidates, scores, image_count, weight, *, rank_tie_break=1e-8, cost_scale=10**9):
    return plain_flow(
        candidates, scores, image_count, rank_tie_break=rank_tie_break, cost_scale=cost_scale
    ).solve(weight)


def test_zero_weight_equals_syncs_independent_argmax() -> None:
    candidates, scores = crowded()
    flow = solve(candidates, scores, 30, 0.0, rank_tie_break=1e-8, cost_scale=10**9)
    argmax = independent_argmax(candidates, scores)
    np.testing.assert_array_equal(flow.ranks, argmax.ranks)
    np.testing.assert_array_equal(flow.image_rows, argmax.image_rows)


def test_flow_is_the_exact_optimum_of_the_convex_objective() -> None:
    rng = np.random.default_rng(3)
    n, m, k, weight = 6, 4, 2, 0.3
    candidates = np.stack([rng.choice(m, size=k, replace=False) for _ in range(n)])
    scores = rng.uniform(0.0, 1.0, size=(n, k))
    result = solve(candidates, scores, m, weight, rank_tie_break=0.0)
    best = min(
        objective(
            scores[np.arange(n), ranks],
            np.bincount(candidates[np.arange(n), ranks], minlength=m),
            weight,
        )["objective"]
        for ranks in map(np.array, itertools.product(range(k), repeat=n))
    )
    assert result.diagnostics["objective"] == pytest.approx(best, abs=1e-6)


def test_reuse_penalty_spreads_the_usage_monotonically() -> None:
    candidates, scores = crowded()
    flow = plain_flow(candidates, scores, 30)
    best = scores.max(axis=1)
    effective, losses = [], []
    for weight in (0.0, 0.05, 0.2, 1.0):
        result = flow.solve(weight)
        statistics = assignment_statistics(result.image_rows, result.scores, best, 30)
        effective.append(statistics["effective_images"])
        losses.append(statistics["mean_loss_vs_own_best"])
        assert statistics["pairs"] == 40 and (result.image_rows >= 0).all()
    assert effective == sorted(effective) and effective[-1] > effective[0]
    assert losses == sorted(losses)


def test_reuse_marginals_sum_to_n_log_n() -> None:
    for uses in (1, 2, 7, 30):
        assert reuse_marginals(np.arange(1, uses + 1)).sum() == pytest.approx(uses * np.log(uses))


def test_graph_rejects_repeated_candidates_and_out_of_pool_rows() -> None:
    with pytest.raises(IntegrityError):
        plain_flow(np.array([[0, 0]]), np.ones((1, 2)), 2)
    with pytest.raises(IntegrityError):
        plain_flow(np.array([[0, 5]]), np.ones((1, 2)), 2)


def test_a_problem_solves_any_weight_like_a_construction_from_scratch() -> None:
    candidates, scores = crowded(n=60, m=25, k=6, seed=4)
    candidates[::7, -2:] = -1  # captions with fewer candidates
    scores = scores.astype(np.float32)
    problem = plain_flow(candidates, scores, 25)
    for weight in (0.0, 0.075, 1.0, 0.0):  # the cached structure is reused, also after a w > 0
        result = problem.solve(weight)
        fresh = solve(candidates, scores, 25, weight)
        np.testing.assert_array_equal(result.ranks, fresh.ranks)
        assert result.diagnostics["certified"] is True
        assert (
            result.diagnostics["maximum_quantization_error"]
            == fresh.diagnostics["maximum_quantization_error"]
        )
        assert result.diagnostics["integer_objective"] == fresh.diagnostics["integer_objective"]
    np.testing.assert_array_equal(
        problem.best_scores, np.where(candidates >= 0, scores, -np.inf).max(axis=1)
    )


SCALE = 1_000_000


def use_costs(weight: float, uses: int) -> np.ndarray:
    if not weight:
        return np.zeros(uses, dtype=np.int64)
    return np.rint(weight * reuse_marginals(np.arange(1, uses + 1)) * SCALE).astype(np.int64)


def random_problem(rng: np.random.Generator):
    """A small graph with many exact ties, missing arcs and a few popular images."""
    n, images, k = int(rng.integers(1, 7)), int(rng.integers(1, 6)), int(rng.integers(1, 4))
    k = min(k, images)
    levels = int(rng.choice([1, 2, 5, 1000]))
    start, arc_image, arc_cost = [0], [], []
    for _ in range(n):
        size = int(rng.integers(1, k + 1))
        arc_image += rng.choice(images, size=size, replace=False).tolist()
        arc_cost += (rng.integers(0, levels + 1, size) * SCALE // levels).tolist()
        start.append(len(arc_image))
    return (
        np.array(start, dtype=np.int64),
        np.array(arc_image, dtype=np.int64),
        np.array(arc_cost, dtype=np.int64),
        images,
    )


def exhaustive(start, arc_image, arc_cost, slot, images, exits) -> int:
    """The optimum by trying every assignment."""
    n = len(start) - 1
    total_use = np.concatenate(([0], np.cumsum(slot)))
    options = [
        [*range(start[i], start[i + 1]), *([LEFT] if exits is not None else [])] for i in range(n)
    ]
    best = None
    for pick in itertools.product(*options):
        cost, counts = 0, np.zeros(images, dtype=np.int64)
        for i, arc in enumerate(pick):
            if arc == LEFT:
                cost += int(exits[i])
            else:
                cost += int(arc_cost[arc])
                counts[arc_image[arc]] += 1
        cost += int(total_use[counts].sum())
        best = cost if best is None else min(best, cost)
    return best


def integer_cost(arc_cost, slot, placement: Placement, exits) -> int:
    total_use = np.concatenate(([0], np.cumsum(slot)))
    kept = placement.chosen >= 0
    leaving = int(exits[~kept].sum()) if exits is not None else 0
    return (
        int(arc_cost[placement.chosen[kept]].sum()) + leaving + int(total_use[placement.load].sum())
    )


@pytest.mark.parametrize("seed", range(150))
def test_the_answer_is_the_optimum_of_exhaustive_search_and_carries_its_proof(seed) -> None:
    rng = np.random.default_rng(seed)
    start, arc_image, arc_cost, images = random_problem(rng)
    n = len(start) - 1
    slot = use_costs(float(rng.choice([0.0, 0.01, 0.3, 1.0, 3.0])), n + 2)
    exits = None
    if rng.random() < 0.5:
        exits = rng.integers(0, 2 * SCALE, n).astype(np.int64)
    placement = place(start, arc_image, arc_cost, slot, images, exits)
    assert certify(start, arc_image, arc_cost, slot, placement, exits)["certified"]
    assert integer_cost(arc_cost, slot, placement, exits) == exhaustive(
        start, arc_image, arc_cost, slot, images, exits
    )


def solved():
    """Three captions that want one image, with a dearer second choice for each."""
    start = np.array([0, 2, 4, 6], dtype=np.int64)
    arc_image = np.array([0, 1, 0, 2, 0, 3], dtype=np.int64)
    arc_cost = np.array([0, 100, 0, 100, 0, 100], dtype=np.int64)
    slot = np.array([0, 50, 80, 110], dtype=np.int64)
    return start, arc_image, arc_cost, slot, place(start, arc_image, arc_cost, slot, 4)


def test_the_proof_rejects_broken_answers() -> None:
    start, arc_image, arc_cost, slot, good = solved()
    assert certify(start, arc_image, arc_cost, slot, good)["certified"]
    moved = good.chosen.copy()
    caption = int(np.flatnonzero(good.chosen == start[:-1])[0])  # a caption on the shared image
    moved[caption] = start[caption] + 1
    load = np.bincount(arc_image[moved], minlength=4)
    assert not certify(start, arc_image, arc_cost, slot, good._replace(chosen=moved, load=load))[
        "certified"
    ]
    price = good.v.copy()
    price[0] = slot[good.load[0]] + 1  # above the next use of the image
    assert not certify(start, arc_image, arc_cost, slot, good._replace(v=price))["certified"]
    extra = good.load.copy()
    extra[3] += 1
    assert not certify(start, arc_image, arc_cost, slot, good._replace(load=extra))["certified"]
    gone = good.chosen.copy()
    gone[0] = LEFT
    assert not certify(start, arc_image, arc_cost, slot, good._replace(chosen=gone))["certified"]
    assert not certify(start, arc_image, arc_cost, slot, good._replace(chosen=np.full(3, -1)))[
        "certified"
    ]


def test_a_caption_leaves_only_when_every_way_of_staying_costs_more() -> None:
    start = np.array([0, 1, 2], dtype=np.int64)
    arc_image = np.array([0, 0], dtype=np.int64)
    arc_cost = np.array([10, 10], dtype=np.int64)
    slot = np.array([0, 100, 200], dtype=np.int64)
    exits = np.array([50, 500], dtype=np.int64)  # the second use costs 110 against exit 50
    placement = place(start, arc_image, arc_cost, slot, 1, exits)
    assert placement.chosen.tolist() == [LEFT, 1]
    assert certify(start, arc_image, arc_cost, slot, placement, exits)["certified"]


def test_a_caption_with_no_arc_and_no_exit_is_refused() -> None:
    with pytest.raises(ValueError, match="no candidate and no exit"):
        place(
            np.array([0, 0], dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(2, dtype=np.int64),
            1,
        )
