"""The construction ``multi_image_no_reuse``: ``multi_image`` with the reuse weight fixed at 0, no
search. With weight 0 a flow has no price for using a picture again, so every caption takes its best
allowed candidate (the lowest rank on equal scores), pass by pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN
from caption_curation.pairing.construction import (
    NO_REUSE_WEIGHT,
    NUM_OTHER_PICTURES,
    PASSES_WITHOUT_OWN_PAIR,
)
from caption_curation.pairing.invariants import require_invariants
from fakes.multi_image_graph import build, invariant_arguments, multi_image_graph, own_of

SEEDS = (0, 1, 2, 3)


def best_allowed(score: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, ranks)`` of the best allowed candidate of every caption that has one: the highest
    score, the lowest rank on equal scores (``argmax`` returns the first maximum)."""
    masked = np.where(allowed, score.astype(np.float64), -np.inf)
    rows = np.flatnonzero(allowed.any(axis=1))
    return rows, masked.argmax(axis=1)[rows]


@pytest.mark.parametrize("seed", SEEDS)
def test_the_first_flow_is_each_captions_best_candidate_at_the_minimum_score(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph, "multi_image_no_reuse")
    valid = graph.candidates >= 0
    rows, ranks = best_allowed(graph.score, valid & (graph.score >= graph.min_score))
    np.testing.assert_array_equal(result.first_pairs.caption_row, rows)
    np.testing.assert_array_equal(result.first_pairs.rank, ranks)
    np.testing.assert_array_equal(result.first_pairs.image_row, graph.candidates[rows, ranks])
    assert len(rows) < graph.captions  # some caption left, as in the exit rule of the flow


@pytest.mark.parametrize("seed", SEEDS)
def test_every_pass_of_the_other_pictures_is_each_captions_best_remaining_candidate(
    seed: int,
) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph, "multi_image_no_reuse")
    pairs = result.pairs
    kept = result.kept_rows
    cut, minimum = result.cut_score, result.min_score
    own = own_of(graph)
    # a kept caption without an own pair takes part in the first pass only
    owners = np.isin(kept, pairs.caption_row[pairs.role == ROLE_OWN])
    open_candidates = (
        (graph.candidates[kept] >= 0)
        & ~own[kept]
        & (graph.score[kept] >= cut)
        & (graph.score[kept] >= minimum)
    )
    used = np.zeros_like(open_candidates)
    expected: set[tuple[int, int]] = set()
    for number in range(NUM_OTHER_PICTURES):
        allowed = open_candidates & ~used
        if number >= PASSES_WITHOUT_OWN_PAIR:
            allowed &= owners[:, None]
        positions, ranks = best_allowed(graph.score[kept], allowed)
        used[positions, ranks] = True
        expected |= set(zip(kept[positions].tolist(), ranks.tolist(), strict=True))
    other = pairs.role == ROLE_OTHER
    actual = set(zip(pairs.caption_row[other].tolist(), pairs.rank[other].tolist(), strict=True))
    assert actual == expected and len(expected) > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_the_weight_is_zero_and_was_not_searched(seed: int, tmp_path: Path) -> None:
    graph = multi_image_graph(seed=seed)
    tradeoff = tmp_path / "tradeoff"
    result = build(graph, "multi_image_no_reuse", tradeoff=tradeoff)
    assert result.reuse_weight == NO_REUSE_WEIGHT == 0.0
    assert result.points == [] and not tradeoff.exists()
    summary = result.summary
    assert summary.construction == "multi_image_no_reuse"
    assert summary.reuse_weight == 0.0 and summary.reuse_weight_searched is False
    assert summary.weights_solved == ()


@pytest.mark.parametrize("seed", SEEDS)
def test_the_construction_shares_everything_but_the_weight_with_multi_image(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph, "multi_image_no_reuse")
    checks = require_invariants(result.pairs, **invariant_arguments(graph, result))
    assert all(checks.values())
    assert "other_pass_covers_every_caption_with_an_allowed_candidate" in checks
    assert "exit_only_without_a_candidate_at_the_minimum_score" in checks
    # the same roles and the same limit of pictures per caption as the method
    assert result.pairs.role is not None
    main = build(graph, "multi_image")
    assert set(np.unique(result.pairs.role).tolist()) == set(np.unique(main.pairs.role).tolist())
