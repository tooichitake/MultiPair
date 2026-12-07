"""The rule of the later passes of the other pictures: the kept captions with an own pair get up to
``NUM_OTHER_PICTURES`` other pictures, the kept captions without an own pair get one; everything
before the later passes (the first flow, the cut, the own pairs, the first other pass) does not
depend on it."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.pairing.construction import NUM_OTHER_PICTURES, PASSES_WITHOUT_OWN_PAIR
from caption_curation.pairing.invariants import pair_invariants
from caption_curation.pairing.passes import other_pairs
from caption_curation.pairing.result import PairingResult
from fakes.multi_image_graph import (
    MultiImageGraph,
    build,
    invariant_arguments,
    multi_image_graph,
    own_of,
)

SEEDS = (0, 1, 2, 3)


def first_pass_only(graph: MultiImageGraph, result: PairingResult) -> tuple[np.ndarray, np.ndarray]:
    """Row and rank of the other pictures when every kept caption takes part in the first pass
    only."""
    kept = result.kept_rows
    rows, ranks = other_pairs(
        graph.candidates[kept],
        graph.score[kept],
        own_of(graph)[kept],
        result.cut_score,
        result.reuse_weight,
        graph.image_count,
        np.ones(len(kept), dtype=bool),
    )
    return kept[rows], ranks


def big_graph(seed: int) -> MultiImageGraph:
    return multi_image_graph(captions=300, width=12, renders=60, seed=seed)


def per_caption(pairs: Pairs, role: int, captions: int) -> np.ndarray:
    chosen = pairs.role == role
    return np.bincount(pairs.caption_row[chosen].astype(np.int64), minlength=captions)


def cells(pairs: Pairs) -> set[tuple[int, int]]:
    return set(zip(pairs.caption_row.tolist(), pairs.rank.tolist(), strict=True))


def checks_of(graph: MultiImageGraph, pairs: Pairs, result: PairingResult) -> dict[str, bool]:
    return pair_invariants(pairs, **invariant_arguments(graph, result))


@pytest.mark.parametrize("seed", SEEDS)
def test_a_caption_without_an_own_pair_gets_one_other_picture_and_the_others_up_to_three(
    seed: int,
) -> None:
    graph = big_graph(seed)
    result = build(graph)
    n = graph.captions
    own = per_caption(result.pairs, ROLE_OWN, n) > 0
    others = per_caption(result.pairs, ROLE_OTHER, n)
    kept = np.zeros(n, dtype=bool)
    kept[result.kept_rows] = True
    assert (own & kept).any() and (~own & kept).any()  # both classes exist
    assert (others[~own] <= PASSES_WITHOUT_OWN_PAIR).all()
    assert others[own].max() == NUM_OTHER_PICTURES
    # a pass places a caption exactly when an allowed candidate is left: a caption without an own
    # pair has the picture of the first pass whenever the single-pass build gives it one
    single = np.bincount(first_pass_only(graph, result)[0], minlength=n)
    np.testing.assert_array_equal(others[~own], single[~own])
    checks = checks_of(graph, result.pairs, result)
    assert checks["captions_without_an_own_pair_have_one_other_picture_at_most"]
    assert checks["two_other_pictures_only_with_an_own_pair"]
    assert all(checks.values()) and len(checks) >= 17


@pytest.mark.parametrize("seed", SEEDS)
def test_the_first_pass_is_the_same_flow_with_or_without_the_later_passes(seed: int) -> None:
    graph = big_graph(seed)
    result = build(graph)
    rows, ranks = first_pass_only(graph, result)
    other = result.pairs.subset(result.pairs.role == ROLE_OTHER)
    assert set(zip(rows.tolist(), ranks.tolist(), strict=True)) <= cells(other)
    assert len(other) > len(rows)  # the later passes add pictures


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariants_catch_a_second_picture_of_a_caption_without_an_own_pair(
    seed: int,
) -> None:
    graph = big_graph(seed)
    result = build(graph)
    pairs = result.pairs
    n = graph.captions
    owners = per_caption(pairs, ROLE_OWN, n) > 0
    others = per_caption(pairs, ROLE_OTHER, n)
    own = own_of(graph)
    allowed = (graph.score >= result.cut_score) & (graph.score >= result.min_score) & ~own
    used = cells(pairs)
    for row in result.kept_rows:
        spare = [rank for rank in np.flatnonzero(allowed[row]) if (int(row), int(rank)) not in used]
        if not owners[row] and others[row] == 1 and spare:
            rank = int(spare[0])
            break
    else:
        pytest.skip("no caption without an own pair has a spare other candidate")
    rows = np.concatenate([pairs.caption_row, [row]]).astype(np.int32)
    order = np.argsort(rows, kind="stable")
    image = graph.candidates[row, rank]
    corrupt = Pairs(
        rows[order],
        np.concatenate([pairs.image_row, [image]])[order],
        np.concatenate([pairs.rank, [rank]]).astype(np.int16)[order],
        np.concatenate([pairs.score, [graph.score[row, rank]]]).astype(np.float32)[order],
        np.concatenate([pairs.origin, [image >= graph.pool_images]]).astype(np.int8)[order],
        np.concatenate([pairs.role, [ROLE_OTHER]]).astype(np.int8)[order],
    )
    checks = checks_of(graph, corrupt, result)
    assert not checks["captions_without_an_own_pair_have_one_other_picture_at_most"]
    assert not checks["two_other_pictures_only_with_an_own_pair"]
