"""The flow over an allowed set with an exit: certified, optimal, leaving exactly the captions
without an allowed candidate, and the registered flow when everything is allowed."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from caption_curation.assignment import masked_flow
from caption_curation.assignment.flow import reuse_marginals
from caption_curation.assignment.knee import KNEE_X, KNEE_Y, kneedle
from caption_curation.assignment.masked_flow import MaskedFlow
from caption_curation.assignment.weight_record import graph_fingerprint, search_weight
from caption_curation.utils.integrity import IntegrityError

TIE, SCALE, EXIT = 1e-8, 1_000_000_000, 50.0


def random_graph(captions: int, width: int, images: int, seed: int):
    """Candidates that favour a few popular images; coarse scores, so exact ties are common."""
    rng = np.random.default_rng(seed)
    popularity = rng.dirichlet(np.full(images, 0.3))
    candidates = np.stack(
        [rng.choice(images, size=width, replace=False, p=popularity) for _ in range(captions)]
    )
    return candidates, np.round(rng.uniform(0.5, 1.0, size=(captions, width)), 2)


def masked_flow_of(candidates, score, allowed, images, *, exit_cost=EXIT) -> MaskedFlow:
    return MaskedFlow(
        candidates,
        score,
        allowed,
        images,
        rank_tie_break=TIE,
        cost_scale=SCALE,
        exit_cost=exit_cost,
    )


def test_a_flow_without_an_exit_keeps_every_caption_at_the_optimal_integer_cost() -> None:
    candidates, score = random_graph(6, 3, 4, seed=1)
    allowed = np.ones_like(score, dtype=bool)
    flow = masked_flow_of(candidates, score, allowed, 4, exit_cost=None)
    for weight in (0.0, 0.05, 0.3, 1.0):
        result = flow.solve(weight)
        assert (result.ranks >= 0).all() and result.diagnostics["left"] == 0
        assert result.diagnostics["solver"] == "shortest_path"
        assert result.diagnostics["integer_objective"] == integer_optimum(
            candidates, score, allowed, weight, exit_cost=EXIT * 1000
        )


def integer_optimum(candidates, score, allowed, weight, exit_cost=EXIT) -> int:
    """The cheapest integer cost over every choice of one allowed candidate or the exit per
    caption, from the registered formulas and nothing of the solver."""
    n = len(candidates)
    arc_cost = np.rint(((1.0 - score) + TIE * np.arange(score.shape[1])) * SCALE).astype(np.int64)
    use = np.rint(weight * reuse_marginals(np.arange(1, n + 2)) * SCALE).astype(np.int64)
    cumulative = np.concatenate(([0], np.cumsum(use)))
    exit_price = int(round(exit_cost * SCALE))  # noqa: RUF046
    options = [[*np.flatnonzero(allowed[i]), -1] for i in range(n)]
    best = None
    for choice in itertools.product(*options):
        images = [candidates[i, k] for i, k in enumerate(choice) if k >= 0]
        counts = np.bincount(images, minlength=candidates.max() + 1) if images else np.zeros(1, int)
        total = sum(arc_cost[i, k] if k >= 0 else exit_price for i, k in enumerate(choice))
        total += int(cumulative[counts].sum())
        best = total if best is None else min(best, total)
    return best


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("weight", [0.0, 0.4, 1.0])
def test_flows_are_certified_and_optimal_on_tiny_instances(seed: int, weight: float) -> None:
    rng = np.random.default_rng(seed)
    n, k, images = 6, 3, 4
    candidates, score = random_graph(n, k, images, seed=seed + 100)
    allowed = rng.random((n, k)) < 0.7
    allowed[0] = True  # at least one caption has candidates, so the flow is not empty
    result = masked_flow_of(candidates, score, allowed, images).solve(weight)
    assert result.diagnostics["certified"] is True
    assert result.diagnostics["integer_objective"] == integer_optimum(
        candidates, score, allowed, weight
    )


def test_a_failed_optimality_proof_stops_the_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    candidates, score = random_graph(10, 4, 8, seed=2)
    flow = masked_flow_of(candidates, score, np.ones_like(score, dtype=bool), 8)
    monkeypatch.setattr(masked_flow, "certify", lambda *args: {"certified": False})
    with pytest.raises(IntegrityError, match="optimality"):
        flow.solve(0.1)


@pytest.mark.parametrize("weight", [0.0, 0.1, 1.0])
def test_exit_only_without_an_allowed_candidate(weight: float) -> None:
    rng = np.random.default_rng(7)
    candidates, score = random_graph(200, 5, 40, seed=3)
    allowed = rng.random(score.shape) < 0.45
    allowed[::7] = False  # some captions have nothing at all
    result = masked_flow_of(candidates, score, allowed, 40).solve(weight)
    left = result.ranks < 0
    np.testing.assert_array_equal(left, ~allowed.any(axis=1))
    stayed = np.flatnonzero(~left)
    assert allowed[stayed, result.ranks[stayed]].all()  # only existing arcs are used
    np.testing.assert_array_equal(
        result.image_rows[stayed], candidates[stayed, result.ranks[stayed]]
    )
    assert (result.image_rows[left] == -1).all() and np.isnan(result.scores[left]).all()
    assert result.diagnostics["kept"] + result.diagnostics["left"] == 200


def test_zero_weight_takes_the_best_allowed_candidate_of_every_caption() -> None:
    candidates, score = random_graph(120, 6, 30, seed=4)
    allowed = np.random.default_rng(8).random(score.shape) < 0.6
    result = masked_flow_of(candidates, score, allowed, 30).solve(0.0)
    masked = np.where(allowed, score, -np.inf)
    stayed = allowed.any(axis=1)
    np.testing.assert_array_equal(result.ranks[stayed], masked.argmax(axis=1)[stayed])  # first max


def test_the_exit_price_must_exceed_every_pair_cost_plus_every_use_price() -> None:
    candidates, score = random_graph(20, 4, 10, seed=5)
    allowed = np.ones_like(score, dtype=bool)
    flow = masked_flow_of(candidates, score, allowed, 10, exit_cost=1.0)
    with pytest.raises(IntegrityError, match="exit price"):
        flow.solve(0.2)
    # a price above the bound is accepted for any weight of the registered interval
    masked_flow_of(candidates, score, allowed, 10, exit_cost=50.0).solve(1.0)


def test_a_caption_without_a_candidate_needs_an_exit_and_inputs_are_checked() -> None:
    candidates, score = random_graph(10, 4, 10, seed=6)
    allowed = np.ones_like(score, dtype=bool)
    allowed[3] = False
    with pytest.raises(IntegrityError, match="needs an allowed candidate"):
        masked_flow_of(candidates, score, allowed, 10, exit_cost=None)
    with pytest.raises(IntegrityError, match="one shape"):
        masked_flow_of(candidates, score[:, :3], allowed, 10)
    with pytest.raises(IntegrityError, match="exceeds the pool"):
        masked_flow_of(candidates, score, allowed, 5)
    repeated = candidates.copy()
    repeated[:, 1] = repeated[:, 0]
    with pytest.raises(IntegrityError, match="twice"):
        masked_flow_of(repeated, score, allowed, 10)
    repeated_not_allowed = allowed.copy()
    repeated_not_allowed[:, 1] = False  # a repeat that is not allowed is not in the graph
    masked_flow_of(repeated, score, repeated_not_allowed, 10).solve(0.1)


def test_padding_candidates_are_never_allowed() -> None:
    candidates, score = random_graph(10, 4, 10, seed=9)
    candidates[:, 3] = -1
    result = masked_flow_of(candidates, score, np.ones_like(score, dtype=bool), 10).solve(0.1)
    assert (result.ranks >= 0).all() and (result.ranks < 3).all()


def test_the_loss_is_measured_against_the_best_allowed_candidate() -> None:
    candidates, score = random_graph(30, 4, 12, seed=10)
    allowed = np.random.default_rng(11).random(score.shape) < 0.7
    allowed[:, 0] = True
    flow = masked_flow_of(candidates, score, allowed, 12)
    point, result = flow.solve_point(0.0)
    assert point.statistics[KNEE_X] == 0.0  # w = 0 takes the best allowed candidate
    assert point.statistics["kept"] == 30 and point.statistics["left"] == 0
    point, result = flow.solve_point(1.0)
    best = np.where(allowed, score, -np.inf).max(axis=1)
    assert point.statistics[KNEE_X] == pytest.approx((best - result.scores).mean())
    assert point.statistics[KNEE_Y] > 0 and point.statistics["solver"]["solve_seconds"] >= 0


def test_the_diagnostics_name_the_graph_and_the_solver(tmp_path: Path) -> None:
    candidates, score = random_graph(60, 5, 25, seed=12)
    plain = masked_flow_of(candidates, score, np.ones_like(score, dtype=bool), 25, exit_cost=None)
    masked = masked_flow_of(candidates, score, np.ones_like(score, dtype=bool), 25)
    for flow, solver in ((plain, "shortest_path"), (masked, "shortest_path_masked")):
        diagnostics = flow.solve(0.1).diagnostics
        assert diagnostics["solver"] == solver and diagnostics["nodes"] == 60 + 25 + 1
        assert diagnostics["optimality_gap_bound"] == (
            2 * 60 * diagnostics["maximum_quantization_error"]
        )
    points = search_weight(plain.solve_point)  # in memory: nothing is recorded
    assert all(p.statistics["kept"] == 60 and p.statistics["left"] == 0 for p in points)
    assert KNEE_Y in points[0].statistics and 0 <= kneedle(points)[0] < len(points)


def test_a_recorded_masked_flow_search_resumes_without_solving_again(tmp_path: Path) -> None:
    candidates, score = random_graph(60, 5, 25, seed=13)
    allowed = np.random.default_rng(14).random(score.shape) < 0.8
    flow = masked_flow_of(candidates, score, allowed, 25)
    fingerprint = graph_fingerprint(candidates, score, allowed, images=25)
    points = search_weight(flow.solve_point, tmp_path / "tradeoff", fingerprint=fingerprint)
    assert (tmp_path / "tradeoff" / "w_0" / "pairs.npz").is_file()
    assert (tmp_path / "tradeoff" / "w_1" / "statistics.json").is_file()

    def fail(weight: float):
        raise AssertionError("a recorded weight is read back, not solved again")

    again = search_weight(fail, tmp_path / "tradeoff", fingerprint=fingerprint)
    assert [p.weight for p in again] == [p.weight for p in points]
    assert [p.statistics[KNEE_X] for p in again] == [p.statistics[KNEE_X] for p in points]
