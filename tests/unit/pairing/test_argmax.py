"""The ``argmax`` construction: SynC's independent argmax over the union pool, no flow.

Every caption takes its best round-trip candidate (the lowest rank on equal scores), SynC's count
of the best pairs is kept, one picture per caption. It is the control that isolates what the exact
flow adds to the same pool.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from caption_curation.assignment import masked_flow
from caption_curation.pairing.invariants import pair_invariants, require_invariants
from caption_curation.pairing.passes import argmax_pairs
from caption_curation.retrieval.sync import sync_selection
from caption_curation.utils.integrity import IntegrityError
from fakes import multi_image_graph as fake
from fakes.multi_image_graph import MultiImageGraph, invariant_arguments, multi_image_graph

SEEDS = tuple(range(12))


def build(graph: MultiImageGraph, **limits):
    return fake.build(graph, "argmax", **limits)


def reference_argmax(candidates, score, keep_count):
    """Per caption the first best valid candidate, then the stable top ``keep_count`` by score."""
    ranks, best = [], []
    for row in range(len(candidates)):
        top = max(
            (float(score[row, k]), -k)
            for k in range(candidates.shape[1])
            if candidates[row, k] >= 0
        )
        ranks.append(-top[1])
        best.append(top[0])
    order = sorted(range(len(candidates)), key=lambda row: (-best[row], row))
    return np.array(ranks), np.sort(order[:keep_count])


@pytest.mark.parametrize("seed", SEEDS)
def test_every_caption_takes_its_best_candidate_and_syncs_count_is_kept(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    ranks, kept = reference_argmax(graph.candidates, graph.score, graph.keep_count)
    assert len(result.first_pairs) == graph.captions  # no caption exits
    np.testing.assert_array_equal(result.first_pairs.caption_row, np.arange(graph.captions))
    np.testing.assert_array_equal(result.first_pairs.rank, ranks)
    np.testing.assert_array_equal(result.kept_rows, kept)
    assert result.pairs is result.kept_pairs and result.pairs.role is None
    np.testing.assert_array_equal(result.pairs.caption_row, kept)
    rows = result.pairs.caption_row
    np.testing.assert_array_equal(result.pairs.image_row, graph.candidates[rows, ranks[rows]])
    np.testing.assert_array_equal(result.pairs.score, graph.score[rows, ranks[rows]])
    np.testing.assert_array_equal(
        result.pairs.origin, (result.pairs.image_row >= graph.pool_images).astype(np.int8)
    )
    assert result.cut_score == result.pairs.score.min() and len(result.pairs) == graph.keep_count
    result.pairs.validate(graph.captions, graph.image_count)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_kept_set_is_the_one_syncs_own_selection_gives(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    ratio = (graph.keep_count + 0.5) / graph.captions  # int(N * ratio) == keep_count
    selection = sync_selection(graph.score, ratio)
    np.testing.assert_array_equal(result.kept_rows, selection.kept_rows)
    ranks = np.argmax(graph.score, axis=1)
    np.testing.assert_array_equal(result.first_pairs.rank, ranks)  # np.argmax: first on a tie


def test_no_flow_is_built_and_the_summary_has_no_reuse_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("argmax has no flow")

    monkeypatch.setattr(masked_flow.MaskedFlow, "__init__", forbidden)
    graph = multi_image_graph(seed=1)
    result = build(graph, tradeoff=None)
    summary = result.summary
    assert result.reuse_weight is None and summary.reuse_weight is None
    assert summary.reuse_weight_searched is False and summary.weights_solved == ()
    assert result.points == [] and summary.construction == "argmax"
    assert summary.first_flow_pairs == graph.captions and summary.first_flow_left == 0
    assert summary.pairs == summary.kept_pairs == graph.keep_count
    assert summary.own_pairs is None and summary.captions_with_own is None  # no role column
    assert summary.pictures_per_caption == {"1": graph.keep_count}
    assert 0.0 < summary.render_share < 1.0
    record = summary.to_record()
    assert record["reuse_weight"] is None


@pytest.mark.parametrize("padding", [1.0, 0.0, np.nan, -np.inf])
@pytest.mark.parametrize("seed", range(4))
def test_padding_is_never_a_candidate(seed: int, padding: float) -> None:
    graph = multi_image_graph(seed=seed)
    wide = np.full((graph.captions, 3), -1, dtype=np.int64)
    candidates = np.concatenate([graph.candidates, wide], axis=1)
    score = np.concatenate(
        [graph.score, np.full((graph.captions, 3), padding, dtype=np.float32)], axis=1
    )
    result = fake.build(graph, "argmax", candidates=candidates, score=score)
    plain = build(graph)
    for column in ("caption_row", "image_row", "rank", "score"):
        np.testing.assert_array_equal(getattr(result.pairs, column), getattr(plain.pairs, column))
    require_invariants(
        result.pairs, **invariant_arguments(graph, result, candidates=candidates, score=score)
    )


def test_a_caption_without_any_candidate_or_a_non_finite_score_stops() -> None:
    candidates = np.array([[0, 1], [-1, -1]])
    score = np.array([[0.5, 0.6], [0.9, 0.9]], dtype=np.float32)
    with pytest.raises(IntegrityError, match="no candidate"):
        argmax_pairs(candidates, score, pool_images=2)
    with pytest.raises(IntegrityError, match="finite"):
        argmax_pairs(np.array([[0, 1]]), np.array([[0.5, np.nan]], dtype=np.float32), 2)


@pytest.mark.parametrize("seed", SEEDS)
def test_argmax_equals_a_per_caption_loop_on_random_graphs_with_ties_and_padding(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    captions, width, images = int(rng.integers(5, 40)), int(rng.integers(1, 9)), 50
    candidates = np.stack([rng.permutation(images)[:width] for _ in range(captions)])
    candidates[rng.random(candidates.shape) < 0.2] = -1
    candidates[:, 0] = np.maximum(candidates[:, 0], 0)  # every caption keeps one candidate
    score = np.round(rng.uniform(0.0, 1.0, size=candidates.shape), 1).astype(np.float32)
    score[candidates < 0] = rng.choice([1.0, np.nan, 2.0], size=int((candidates < 0).sum()))
    keep = int(rng.integers(1, captions + 1))
    pairs = argmax_pairs(candidates, score, pool_images=25)
    ranks, _ = reference_argmax(candidates, score, keep)
    np.testing.assert_array_equal(pairs.rank, ranks)
    np.testing.assert_array_equal(pairs.image_row, candidates[np.arange(captions), ranks])
    assert (pairs.image_row >= 0).all()
    np.testing.assert_array_equal(pairs.origin, (pairs.image_row >= 25).astype(np.int8))


def test_the_invariants_catch_a_pair_that_is_not_the_best_candidate() -> None:
    graph = multi_image_graph(seed=0)
    result = build(graph)
    arguments = invariant_arguments(graph, result)
    checks = pair_invariants(result.pairs, **arguments)
    assert all(checks.values())
    assert "exit_only_without_a_candidate_at_the_minimum_score" not in checks
    assert "every_pair_reaches_the_cut" in checks
    assert "every_pair_reaches_the_cut_and_the_minimum_score" not in checks
    # the first kept caption takes a candidate that is not its best: still a candidate, no argmax
    row = int(result.pairs.caption_row[0])
    worst = int(np.argmin(graph.score[row]))
    assert worst != int(result.pairs.rank[0]) and graph.score[row, worst] < result.pairs.score[0]
    worse = dataclasses.replace(
        result.pairs,
        image_row=np.concatenate([[graph.candidates[row, worst]], result.pairs.image_row[1:]]),
        rank=np.concatenate([[worst], result.pairs.rank[1:]]).astype(np.int16),
        score=np.concatenate([[graph.score[row, worst]], result.pairs.score[1:]]).astype(
            np.float32
        ),
        origin=np.concatenate(
            [[graph.candidates[row, worst] >= graph.pool_images], result.pairs.origin[1:]]
        ).astype(np.int8),
    )
    checks = pair_invariants(worse, **{**arguments, "cut_score": float(worse.score.min())})
    assert checks["pairs_are_candidates_of_their_caption"]
    assert not checks["every_pair_is_its_captions_best_candidate"]
