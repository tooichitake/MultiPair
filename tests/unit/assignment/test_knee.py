"""The Kneedle rule and the exact search for the reuse weight, as pure functions of trade-off
points."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.assignment.knee import (
    TradeoffPoint,
    assignment_statistics,
    exact_knee,
    kneedle,
    min_max,
)
from fakes import flow_graph
from fakes.flow_graph import crowded


def test_min_max_scales_to_the_unit_interval_and_flattens_a_constant() -> None:
    np.testing.assert_array_equal(min_max(np.array([2.0, 4.0, 3.0])), [0.0, 1.0, 0.5])
    np.testing.assert_array_equal(min_max(np.array([5.0, 5.0])), [0.0, 0.0])


def test_kneedle_takes_the_largest_normalized_gain() -> None:
    curve = [(0.0, 100.0), (0.001, 160.0), (0.004, 180.0), (0.02, 190.0), (0.05, 195.0)]
    points = [
        TradeoffPoint(index, {"mean_loss_vs_own_best": x, "effective_images": y})
        for index, (x, y) in enumerate(curve)
    ]
    index, scores = kneedle(points)
    assert index == 2 and scores[0] == 0.0 and scores[-1] == 0.0


def test_assignment_statistics_effective_images_is_exp_entropy_in_row_order() -> None:
    rows = np.array([0, 0, 1, 2, 2, 2])
    scores = np.array([1.0, 0.9, 1.0, 0.8, 0.8, 0.7])
    statistics = assignment_statistics(rows, scores, np.ones(6), 4)
    share = np.array([2, 1, 3]) / 6
    assert statistics["effective_images"] == float(np.exp(-(share * np.log(share)).sum()))
    assert statistics["reuse_histogram"] == {"0": 1, "1": 1, "2": 1, "3": 1}
    assert statistics["mean_loss_vs_own_best"] == pytest.approx(np.mean(1 - scores))


def test_exact_knee_matches_a_fine_grid_search_of_the_same_criterion() -> None:
    candidates, scores = crowded(n=120, m=40, k=6, seed=3)
    problem = flow_graph.plain_flow(candidates, scores, 40)
    solved: list[float] = []

    def evaluate(weight: float) -> TradeoffPoint:
        solved.append(weight)
        point, _ = problem.solve_point(weight)
        return point

    points = exact_knee(evaluate, 0.0, 1.0, tolerance=1e-3, max_solves=16)
    chosen = points[kneedle(points)[0]].weight
    assert solved[:2] == [0.0, 1.0] and len(solved) == len(set(solved)) <= 16
    assert [point.weight for point in points] == sorted(solved)

    fine = np.concatenate([[0.0], np.geomspace(0.002, 1.0, 120)])
    fine_points = [problem.solve_point(float(w))[0] for w in fine]
    fine_scores = kneedle(fine_points)[1]
    # the criterion at the exact weight is at least the best on the fine grid (small slack for the
    # staircase of this tiny instance) and the weight is inside the interval
    exact_score = kneedle(points)[1][kneedle(points)[0]]
    assert 0.0 <= chosen <= 1.0 and exact_score >= max(fine_scores) - 0.05
    assert (
        dict(zip((p.weight for p in points), kneedle(points)[1], strict=True))[chosen]
        == exact_score
    )


def test_exact_knee_without_a_trade_off_takes_the_lower_end() -> None:
    flat = lambda weight: TradeoffPoint(  # noqa: E731
        weight, {"mean_loss_vs_own_best": 0.0, "effective_images": 10.0}
    )
    points = exact_knee(flat, 0.0, 1.0)
    assert [point.weight for point in points] == [0.0, 1.0]
    assert points[kneedle(points)[0]].weight == 0.0
