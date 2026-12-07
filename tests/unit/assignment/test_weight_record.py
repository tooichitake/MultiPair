"""The record of the reuse-weight search on a candidate graph (library code any image pool can
call)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.assignment.flow import COST_SCALE, RANK_TIE_BREAK
from caption_curation.assignment.knee import KNEE_X, kneedle
from caption_curation.assignment.masked_flow import MaskedFlow
from caption_curation.assignment.weight_record import (
    graph_fingerprint,
    knee_search,
    plot_arguments,
    problem_fingerprint,
    search_weight,
    select_weight,
    weight_dir,
)
from caption_curation.data.pairs import Pairs
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import read_json
from caption_curation.viz.curation import plot_weight_tradeoff
from fakes import flow_graph
from fakes.flow_graph import crowded

PAIR_FIELDS = ("caption_row", "image_row", "rank", "score", "origin")
CAPTIONS, POOL, K = 40, 60, 5  # a pool larger than the caption count (a later pool of all attempts)


def graph(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return crowded(CAPTIONS, POOL, K, seed)


def plain_flow(candidates: np.ndarray, scores: np.ndarray) -> MaskedFlow:
    """The stage-02 flow."""
    return flow_graph.plain_flow(candidates, scores, POOL)


def test_the_weight_search_solves_a_larger_pool_selects_the_knee_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates, scores = graph()
    problem = plain_flow(candidates, scores)
    assert problem.image_count == POOL and problem.captions == CAPTIONS
    tradeoff = tmp_path / "tradeoff"
    fingerprint = problem_fingerprint(candidates, scores, POOL)
    solves: list[float] = []
    solve = MaskedFlow.solve

    def counting(self, weight):
        solves.append(weight)
        return solve(self, weight)

    monkeypatch.setattr(MaskedFlow, "solve", counting)
    points, knee, result = knee_search(problem, tradeoff, fingerprint=fingerprint)
    weights = [point.weight for point in points]
    assert weights == sorted(weights) and weights[0] == 0.0 and weights[-1] == 1.0
    assert sorted(solves) == weights  # the knee is the search's own solve, not a second one
    for weight in weights:
        recorded = Pairs.load(weight_dir(tradeoff, weight) / "pairs.npz")
        recorded.validate(CAPTIONS, POOL)
        assert len(recorded) == CAPTIONS
        assert read_json(weight_dir(tradeoff, weight) / "statistics.json")["weight"] == weight

    chosen = select_weight(points, tradeoff)
    assert chosen == knee == points[kneedle(points)[0]].weight
    selection = read_json(tradeoff / "selection.json")
    assert selection["chosen_weight"] == chosen and selection["solved_weights"] == weights
    plot_weight_tradeoff(**plot_arguments(points), path=tradeoff / "tradeoff.png")
    assert (tradeoff / "tradeoff.png").is_file()
    pairs = Pairs.from_assignment(result.image_rows, result.ranks, result.scores)
    stored = Pairs.load(weight_dir(tradeoff, chosen) / "pairs.npz")
    assert all(np.array_equal(getattr(pairs, name), getattr(stored, name)) for name in PAIR_FIELDS)

    solves.clear()
    again, again_knee, again_result = knee_search(  # a resumed search
        problem, tradeoff, fingerprint=fingerprint
    )
    assert solves == [knee]  # the points are read back, only the knee is solved
    assert [point.weight for point in again] == weights and again_knee == knee
    assert [point.statistics[KNEE_X] for point in again] == [
        point.statistics[KNEE_X] for point in points
    ]
    np.testing.assert_array_equal(again_result.image_rows, result.image_rows)
    np.testing.assert_array_equal(again_result.ranks, result.ranks)


def test_a_recorded_search_needs_a_fingerprint_and_carries_it(tmp_path: Path) -> None:
    candidates, scores = graph()
    problem = plain_flow(candidates, scores)
    with pytest.raises(IntegrityError, match="fingerprint"):
        search_weight(problem.solve_point, tmp_path / "tradeoff")
    assert not (tmp_path / "tradeoff").exists()  # refused before anything was solved or written
    fingerprint = problem_fingerprint(candidates, scores, POOL)
    search_weight(problem.solve_point, tmp_path / "tradeoff", fingerprint=fingerprint)
    for statistics in (tmp_path / "tradeoff").glob("w_*/statistics.json"):
        assert read_json(statistics)["fingerprint"] == fingerprint
    # an in-memory search needs none
    assert search_weight(problem.solve_point)


def test_a_tradeoff_directory_of_another_graph_is_refused_not_read_back(tmp_path: Path) -> None:
    """A stale directory once gave graph B the weight of graph A."""
    tradeoff = tmp_path / "tradeoff"
    candidates_a, scores_a = graph(seed=0)
    problem_a = plain_flow(candidates_a, scores_a)
    fingerprint_a = problem_fingerprint(candidates_a, scores_a, POOL)
    search_weight(problem_a.solve_point, tradeoff, fingerprint=fingerprint_a)
    recorded = {path: path.read_bytes() for path in tradeoff.glob("w_*/statistics.json")}

    candidates_b, scores_b = graph(seed=1)
    problem_b = plain_flow(candidates_b, scores_b)
    fingerprint_b = problem_fingerprint(candidates_b, scores_b, POOL)
    assert fingerprint_a != fingerprint_b
    with pytest.raises(IntegrityError, match="another graph"):
        search_weight(problem_b.solve_point, tradeoff, fingerprint=fingerprint_b)
    assert {path: path.read_bytes() for path in tradeoff.glob("w_*/statistics.json")} == recorded
    # a directory written before the fingerprint existed is refused the same way
    for path in tradeoff.glob("w_*/statistics.json"):
        statistics = read_json(path)
        del statistics["fingerprint"]
        path.write_text(json.dumps(statistics))
    with pytest.raises(IntegrityError, match="another graph"):
        search_weight(problem_a.solve_point, tradeoff, fingerprint=fingerprint_a)


def test_the_fingerprint_changes_with_any_part_of_the_graph_or_the_flow_settings() -> None:
    candidates, scores = graph()
    base = problem_fingerprint(candidates, scores, POOL)
    assert base == problem_fingerprint(candidates.copy(), scores.copy(), POOL)
    moved = candidates.copy()
    moved[0, 1] = (moved[0, 1] + 1) % POOL
    assert problem_fingerprint(moved, scores, POOL) != base
    changed = scores.copy()
    changed[3, 2] += 1e-12
    assert problem_fingerprint(candidates, changed, POOL) != base
    assert problem_fingerprint(candidates, scores, POOL + 1) != base
    same = graph_fingerprint(
        candidates,
        scores.astype(np.float64),
        image_count=POOL,
        rank_tie_break=RANK_TIE_BREAK,
        cost_scale=COST_SCALE,
    )
    assert same == base  # the fingerprint of the stage-02 flow names the two flow constants
    other = graph_fingerprint(
        candidates, scores, image_count=POOL, rank_tie_break=1e-7, cost_scale=COST_SCALE
    )
    assert other != base
    # the shape and the dtype are part of it: the same bytes in another layout differ
    assert graph_fingerprint(candidates.reshape(-1, 1)) != graph_fingerprint(
        candidates.reshape(1, -1)
    )
    assert graph_fingerprint(candidates, kind="a") != graph_fingerprint(candidates, kind="b")
    mask = np.ones(candidates.shape, dtype=bool)
    assert graph_fingerprint(candidates, scores, mask) != graph_fingerprint(
        candidates, scores, mask & (candidates > 0)
    )
