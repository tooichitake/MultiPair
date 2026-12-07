"""Scores in one dtype, padding that is never a candidate, and the invariants added with them.

Production scores are float32 (the stored candidate graph, the pair files). A caller that scores in
float64 must get the pairs of the float32-rounded scores, with every pair at or above the cut.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN
from caption_curation.pairing.invariants import pair_invariants, require_invariants
from fakes.multi_image_graph import MultiImageGraph, build, invariant_arguments, multi_image_graph

SEEDS = (0, 1, 2, 3)


def columns(result):
    return {
        name: getattr(result.pairs, name)
        for name in ("caption_row", "image_row", "rank", "score", "origin", "role")
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_float64_scores_give_the_pairs_of_their_float32_rounding(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    noise = np.random.default_rng(seed).uniform(0.0, 1e-7, size=graph.score.shape)
    wide = graph.score.astype(np.float64) + noise  # values no float32 holds
    narrow = wide.astype(np.float32)
    from_wide, from_narrow = build(graph, score=wide), build(graph, score=narrow)
    for name, values in columns(from_wide).items():
        np.testing.assert_array_equal(values, columns(from_narrow)[name], err_msg=name)
    assert from_wide.pairs.score.dtype == np.float32
    assert from_wide.cut_score == from_narrow.cut_score
    assert from_wide.cut_score == float(np.float32(from_wide.cut_score))  # a float32 value
    assert (from_wide.pairs.score >= np.float32(from_wide.cut_score)).all()
    require_invariants(from_wide.pairs, **invariant_arguments(graph, from_wide, score=narrow))


def test_a_cut_pair_whose_float64_score_rounds_up_keeps_its_own_picture() -> None:
    # caption 0's best score 0.8 + 1e-9 is stored as float32(0.8 + 1e-9) > the float64 value; the
    # cut is that stored value, so a float64 comparison would have dropped the caption's own
    # first-flow picture (a kept caption without any pair)
    candidates = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]])
    score = np.full((5, 2), 0.5)
    score[:, 0] = 0.95
    score[0, 0] = 0.8 + 1e-9
    graph = MultiImageGraph(candidates, score, np.arange(5), np.arange(5), 5, np.array([0.5]))
    assert np.float32(score[0, 0]) > score[0, 0]
    result = build(graph, min_score=0.5, keep_count=5)
    assert result.cut_score == float(np.float32(score[0, 0]))
    assert 0 in result.pairs.caption_row  # caption 0 keeps its own picture
    own_pair = result.pairs.subset(
        (result.pairs.caption_row == 0) & (result.pairs.role == ROLE_OWN)
    )
    assert own_pair.image_row.tolist() == [0]


@pytest.mark.parametrize("padding", [1.0, 0.0, np.nan])
@pytest.mark.parametrize("seed", SEEDS)
def test_padding_does_not_change_the_pairs_or_raise_a_false_alarm(
    seed: int, padding: float
) -> None:
    graph = multi_image_graph(seed=seed)
    candidates = np.concatenate(
        [graph.candidates, np.full((graph.captions, 4), -1, dtype=np.int64)], axis=1
    )
    score = np.concatenate(
        [graph.score, np.full((graph.captions, 4), padding, dtype=np.float32)], axis=1
    )
    padded = build(graph, score=score, candidates=candidates)
    plain = build(graph)
    for name, values in columns(padded).items():
        np.testing.assert_array_equal(values, columns(plain)[name], err_msg=name)
    checks = require_invariants(
        padded.pairs, **invariant_arguments(graph, padded, candidates=candidates, score=score)
    )
    assert checks["exit_only_without_a_candidate_at_the_minimum_score"]
    assert checks["other_pass_covers_every_caption_with_an_allowed_candidate"]


@pytest.mark.parametrize("seed", SEEDS)
def test_origin_marks_exactly_the_renders(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    checks = pair_invariants(result.pairs, **invariant_arguments(graph, result))
    assert checks["origin_marks_the_renders"]
    flipped = dataclasses.replace(result.pairs, origin=1 - result.pairs.origin)
    assert not pair_invariants(flipped, **invariant_arguments(graph, result))[
        "origin_marks_the_renders"
    ]


@pytest.mark.parametrize("seed", SEEDS)
def test_the_other_pass_covers_every_caption_that_has_an_allowed_candidate(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    args = invariant_arguments(graph, result)
    checks = pair_invariants(result.pairs, **args)
    name = "other_pass_covers_every_caption_with_an_allowed_candidate"
    assert checks[name]
    pairs = result.pairs
    is_other = pairs.role == ROLE_OTHER
    assert is_other.any()
    # dropping one other pair of a caption that had an allowed candidate breaks the cover
    dropped = pairs.subset(np.arange(len(pairs)) != int(np.flatnonzero(is_other)[0]))
    assert not pair_invariants(dropped, **args)[name]
    # the check is absent when the construction gives no other pictures
    argmax = build(graph, construction="argmax")
    assert name not in pair_invariants(argmax.pairs, **invariant_arguments(graph, argmax))


def test_the_pairing_resumes_its_weight_search_only_on_the_same_graph(tmp_path) -> None:
    """The first flow records its search under ``tradeoff`` with the graph's fingerprint."""
    from caption_curation.utils.integrity import IntegrityError

    tradeoff = tmp_path / "tradeoff"
    graph = multi_image_graph(seed=1)
    first = build(graph, tradeoff=tradeoff)
    assert len(list(tradeoff.glob("w_*/statistics.json"))) == len(first.points)
    again = build(graph, tradeoff=tradeoff)  # the same graph resumes from the records
    assert again.reuse_weight == first.reuse_weight
    np.testing.assert_array_equal(again.pairs.caption_row, first.pairs.caption_row)
    np.testing.assert_array_equal(again.pairs.image_row, first.pairs.image_row)
    np.testing.assert_array_equal(again.first_pairs.image_row, first.first_pairs.image_row)
    with pytest.raises(IntegrityError, match="another graph"):
        build(multi_image_graph(seed=2), tradeoff=tradeoff)
