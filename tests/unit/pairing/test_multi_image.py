"""The own-plus pair construction on random union graphs: the invariants of the method hold for
every construction, the rule of the other pictures holds, the reuse weight is searched once and
used by every flow."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from caption_curation.assignment import masked_flow
from caption_curation.assignment.knee import kneedle
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.pairing import multi_image
from caption_curation.pairing.construction import (
    CONSTRUCTIONS,
    FLOW_CONSTRUCTIONS,
    NUM_OTHER_PICTURES,
    PASSES_WITHOUT_OWN_PAIR,
)
from caption_curation.pairing.invariants import pair_invariants, require_invariants
from caption_curation.pairing.passes import keep_best, other_pairs, own_mask
from caption_curation.utils.integrity import IntegrityError
from fakes.multi_image_graph import build, invariant_arguments, multi_image_graph, own_of

SEEDS = (0, 1, 2, 3)


def drawn_from_own_text(graph, row: int, image: int) -> bool:
    """Whether a picture was drawn from the text of caption ``row``, by plain lookups."""
    source = int(graph.drawn_for[image])
    return graph.caption_group[source] == graph.caption_group[row]


def keys(pairs: Pairs) -> set[tuple[int, int]]:
    return set(zip(pairs.caption_row.tolist(), pairs.image_row.tolist(), strict=True))


@pytest.mark.parametrize("seed", SEEDS)
def test_every_retained_caption_has_a_pair(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    assert len(result.kept_rows) == graph.keep_count == len(result.kept_pairs)
    assert np.isin(result.kept_rows, result.pairs.caption_row).all()
    assert set(result.pairs.caption_row.tolist()) == set(result.kept_rows.tolist())
    histogram = result.summary.pictures_per_caption
    assert sum(histogram.values()) == len(result.kept_rows)  # captions by their number of pictures
    assert sum(int(size) * count for size, count in histogram.items()) == len(result.pairs)


@pytest.mark.parametrize("seed", SEEDS)
def test_other_pictures_follow_the_rule_of_the_method(seed: int) -> None:
    pairs = build(multi_image_graph(seed=seed)).pairs
    own_rows = np.unique(pairs.caption_row[pairs.role == ROLE_OWN])
    rows, counts = np.unique(pairs.caption_row[pairs.role == ROLE_OTHER], return_counts=True)
    with_own = np.isin(rows, own_rows)
    # a caption without an own pair takes part in the first pass only, the others in all of them
    assert counts[~with_own].max(initial=0) <= PASSES_WITHOUT_OWN_PAIR
    assert counts[with_own].max() <= NUM_OTHER_PICTURES
    assert len(keys(pairs)) == len(pairs)  # the pictures of one caption are all different


def test_the_later_passes_give_a_caption_with_an_own_pair_more_pictures() -> None:
    most = 0
    without_own = 0
    for seed in SEEDS:
        pairs = build(multi_image_graph(seed=seed)).pairs
        own_rows = np.unique(pairs.caption_row[pairs.role == ROLE_OWN])
        rows, counts = np.unique(pairs.caption_row[pairs.role == ROLE_OTHER], return_counts=True)
        most = max(most, int(counts[np.isin(rows, own_rows)].max()))
        without_own += int((~np.isin(rows, own_rows)).sum())
    assert most == NUM_OTHER_PICTURES  # some caption gets all of them
    assert without_own > 0  # and captions without an own pair do get their one picture


@pytest.mark.parametrize("seed", SEEDS)
def test_no_other_picture_is_an_own_picture(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    pairs = build(graph).pairs
    others = pairs.subset(pairs.role == ROLE_OTHER)
    assert len(others) > 0
    for row, image in zip(others.caption_row, others.image_row, strict=True):
        assert not drawn_from_own_text(graph, int(row), int(image))
    mine = pairs.subset(pairs.role == ROLE_OWN)
    for row, image in zip(mine.caption_row, mine.image_row, strict=True):
        assert drawn_from_own_text(graph, int(row), int(image))


@pytest.mark.parametrize("seed", SEEDS)
def test_every_pair_reaches_the_cut_and_the_minimum_score(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    assert result.min_score == graph.min_score and result.cut_score >= result.min_score
    assert (result.pairs.score >= result.cut_score).all() and (
        result.kept_pairs.score >= result.cut_score
    ).all()
    assert result.cut_score == result.kept_pairs.score.min()
    assert (result.first_pairs.score >= result.min_score).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_own_pairs_are_own_candidates_in_the_top_k(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    own = own_of(graph)
    mine = result.pairs.subset(result.pairs.role == ROLE_OWN)
    assert len(mine) > 0
    rows, ranks = mine.caption_row, mine.rank.astype(int)
    assert own[rows, ranks].all()
    np.testing.assert_array_equal(graph.candidates[rows, ranks], mine.image_row)
    # all of them: every own picture that a kept caption lists at the cut is a pair of one caption
    # (test_own_pairs.py checks the rule that shares twins' pictures out)
    expected = {
        int(graph.candidates[r, k])
        for r in result.kept_rows
        for k in np.flatnonzero(own[r] & (graph.score[r] >= result.cut_score))
    }
    assert set(mine.image_row.tolist()) == expected
    assert len(set(mine.image_row.tolist())) <= len(mine)


@pytest.mark.parametrize("seed", SEEDS)
def test_pairs_are_candidates_of_their_caption(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    pairs = build(graph).pairs
    rows, ranks = pairs.caption_row.astype(int), pairs.rank.astype(int)
    np.testing.assert_array_equal(graph.candidates[rows, ranks], pairs.image_row)
    np.testing.assert_array_equal(graph.score[rows, ranks], pairs.score)
    assert len(keys(pairs)) == len(pairs)  # no (caption, picture) twice
    np.testing.assert_array_equal(pairs.origin, (pairs.image_row >= graph.pool_images).astype(int))


@pytest.mark.parametrize("construction", CONSTRUCTIONS)
def test_pairs_schema(construction: str, tmp_path: Path) -> None:
    graph = multi_image_graph(seed=1)
    pairs = build(graph, construction).pairs
    # one_image alone repeats a pair (test_control_constructions.py checks its layout)
    pairs.validate(graph.captions, graph.image_count, repeated=construction == "one_image")
    assert pairs.caption_row.dtype == np.int32 and pairs.image_row.dtype == np.int64
    assert pairs.rank.dtype == np.int16 and pairs.score.dtype == np.float32
    assert pairs.origin.dtype == np.int8
    assert (np.diff(pairs.caption_row) >= 0).all()
    if construction == "argmax":
        assert pairs.role is None and (np.diff(pairs.caption_row) > 0).all()
    else:
        assert pairs.role is not None and pairs.role.dtype == np.int8
        assert set(np.unique(pairs.role).tolist()) <= {ROLE_OWN, ROLE_OTHER}
        same = pairs.caption_row[1:] == pairs.caption_row[:-1]
        assert (pairs.role[1:][same] >= pairs.role[:-1][same]).all()  # own pairs come first
    loaded = Pairs.load(pairs.save(tmp_path / "pairs.npz"))
    for column in dataclasses.fields(Pairs):
        a, b = getattr(pairs, column.name), getattr(loaded, column.name)
        assert (a is None and b is None) or np.array_equal(a, b)


def test_output_is_deterministic(tmp_path: Path) -> None:
    graph = multi_image_graph(seed=2)
    first, second = build(graph), build(graph)
    assert first.pairs.save(tmp_path / "a.npz").read_bytes() == (
        second.pairs.save(tmp_path / "b.npz").read_bytes()
    )
    assert first.reuse_weight == second.reuse_weight and first.summary == second.summary


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariant_checks_hold_for_every_construction(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    for construction in CONSTRUCTIONS:
        result = build(graph, construction)
        checks = require_invariants(result.pairs, **invariant_arguments(graph, result))
        assert all(checks.values())
        assert ("exit_only_without_a_candidate_at_the_minimum_score" in checks) == (
            construction in FLOW_CONSTRUCTIONS
        )
        assert "every_retained_caption_has_a_pair" in checks


def test_the_invariant_checks_catch_corrupt_pairs() -> None:
    graph = multi_image_graph(seed=0)
    result = build(graph)
    arguments = invariant_arguments(graph, result)
    pairs = result.pairs
    other_at = int(np.flatnonzero(pairs.role == ROLE_OTHER)[0])
    own_at = int(np.flatnonzero(pairs.role == ROLE_OWN)[0])

    swapped = dataclasses.replace(pairs, role=pairs.role.copy())
    swapped.role[other_at], swapped.role[own_at] = ROLE_OWN, ROLE_OTHER
    checks = pair_invariants(swapped, **arguments)
    assert not checks["own_pairs_are_own_candidates"]
    assert not checks["no_other_picture_is_an_own_picture"]

    lowered = dataclasses.replace(pairs, score=pairs.score.copy())
    lowered.score[0] = np.float32(result.cut_score - 0.01)
    assert not pair_invariants(lowered, **arguments)[
        "every_pair_reaches_the_cut_and_the_minimum_score"
    ]
    assert not pair_invariants(lowered, **arguments)["pairs_are_candidates_of_their_caption"]

    missing_caption = pairs.subset(pairs.caption_row != result.kept_rows[0])
    assert not pair_invariants(missing_caption, **arguments)["every_retained_caption_has_a_pair"]

    reordered = pairs.subset(np.concatenate([[len(pairs) - 1], np.arange(len(pairs) - 1)]))
    assert not pair_invariants(reordered, **arguments)["pairs_are_valid"]

    dropped = pairs.subset(pairs.role != ROLE_OWN)
    assert not pair_invariants(dropped, **arguments)["all_own_candidates_at_the_cut_are_pairs"]

    stray = dataclasses.replace(pairs, caption_row=pairs.caption_row.copy())
    stray.caption_row[-1] = np.int32(
        int(np.setdiff1d(np.arange(graph.captions), result.kept_rows)[0])
    )
    assert not pair_invariants(stray, **arguments)["pairs_belong_to_retained_captions"]

    with pytest.raises(IntegrityError, match="own_pairs_are_own_candidates"):
        require_invariants(swapped, **arguments)


def test_the_exit_rule_is_checked_on_the_first_pass() -> None:
    graph = multi_image_graph(seed=3)
    result = build(graph)
    arguments = invariant_arguments(graph, result)
    left = np.ones(graph.captions, dtype=bool)
    left[result.first_pairs.caption_row] = False
    assert left.any() and (~left).any()  # some captions left, some stayed
    np.testing.assert_array_equal(left, ~(graph.score >= result.min_score).any(axis=1))
    broken = result.first_pairs.subset(np.arange(1, len(result.first_pairs)))  # a caption "left"
    assert not pair_invariants(result.pairs, **{**arguments, "first_pairs": broken})[
        "exit_only_without_a_candidate_at_the_minimum_score"
    ]


def test_keep_best_keeps_the_count_and_breaks_ties_by_position() -> None:
    scores = np.array([0.8, 0.8, 0.8, 0.9, 0.7], dtype=np.float32)
    keep, cut = keep_best(scores, 2)
    assert keep.tolist() == [0, 3] and cut == np.float32(0.8)  # of the three 0.8 the first stays
    keep, cut = keep_best(scores, 4)
    assert keep.tolist() == [0, 1, 2, 3] and cut == np.float32(0.8)
    keep, cut = keep_best(scores, 1)
    assert keep.tolist() == [3] and cut == np.float32(0.9)
    keep, cut = keep_best(scores, 5)
    assert keep.tolist() == [0, 1, 2, 3, 4] and cut == np.float32(0.7)
    for bad in (0, 6):
        with pytest.raises(IntegrityError, match="Cannot keep"):
            keep_best(scores, bad)
    graph = multi_image_graph(seed=0)
    result = build(graph, keep_count=40)
    assert len(result.kept_pairs) == 40 and result.keep_count == 40
    assert result.cut_score == result.kept_pairs.score.min()
    others = np.setdiff1d(
        np.arange(len(result.first_pairs)),
        np.searchsorted(result.first_pairs.caption_row, result.kept_pairs.caption_row),
    )
    assert (
        result.first_pairs.score[others] <= result.cut_score
    ).all()  # nothing dropped beats the cut


@pytest.mark.parametrize("seed", SEEDS)
def test_the_pairs_are_the_kept_first_flow_pairs_plus_own_and_other_pictures(seed: int) -> None:
    graph = multi_image_graph(seed=seed)
    result = build(graph)
    own = result.pairs.subset(result.pairs.role == ROLE_OWN)
    other = result.pairs.subset(result.pairs.role == ROLE_OTHER)
    assert keys(result.kept_pairs) <= keys(result.first_pairs)
    assert not keys(own) & keys(other)  # own and other pairs are disjoint
    assert len(own) + len(other) == len(result.pairs)
    # a retained first-pass picture that is own to its caption is among the own pairs
    mask = own_of(graph)
    kept = result.kept_pairs
    retained_own = {
        (int(r), int(i))
        for r, k, i in zip(kept.caption_row, kept.rank, kept.image_row, strict=True)
        if mask[r, k]
    }
    assert retained_own <= keys(own)
    assert set(result.pairs.caption_row.tolist()) == set(kept.caption_row.tolist())


def test_the_reuse_weight_is_the_kneedle_weight_of_the_graph() -> None:
    graph = multi_image_graph(seed=1)
    searched = build(graph)
    assert searched.points and searched.summary.reuse_weight_searched is True
    assert searched.reuse_weight == searched.points[kneedle(searched.points)[0]].weight
    assert 0.0 <= searched.reuse_weight <= 1.0 and searched.reuse_weight in [
        p.weight for p in searched.points
    ]


def test_the_knee_is_solved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search of n weights, then one flow per other picture: the flow at the knee is the
    search's own solve, not one more."""
    graph = multi_image_graph(seed=2)
    calls = []
    place = masked_flow.place

    def counting(*args, **kwargs):
        calls.append(1)
        return place(*args, **kwargs)

    monkeypatch.setattr(masked_flow, "place", counting)
    result = build(graph)
    assert len(calls) == len(result.points) + NUM_OTHER_PICTURES


def test_the_limits_are_the_stages_and_must_leave_enough_captions() -> None:
    graph = multi_image_graph(seed=0)
    given = build(graph, min_score=0.8, keep_count=30)
    assert given.min_score == 0.8 and given.keep_count == 30 and len(given.kept_pairs) == 30
    with pytest.raises(IntegrityError, match="Cannot keep"):
        build(graph, keep_count=graph.captions + 1)  # fewer captions reach the minimum than asked


def test_an_unknown_construction_is_refused() -> None:
    assert CONSTRUCTIONS == ("multi_image", "multi_image_no_reuse", "argmax", "one_image")
    with pytest.raises(ValueError, match="Unknown pair construction"):
        build(multi_image_graph(seed=0), "first")


def test_own_mask_is_the_candidates_drawn_from_the_captions_text() -> None:
    # captions 0 and 1 share their text; image r < 3 is the SD picture of caption r, image 3 is a
    # render drawn for caption 0, image 4 one drawn for caption 2
    drawn_for = np.array([0, 1, 2, 0, 2])
    group = np.array([0, 0, 2])
    candidates = np.array([[0, 1, 3, 4], [0, 1, 3, 2], [2, 4, 0, -1]])
    by_text = own_mask(candidates, drawn_for, group)
    np.testing.assert_array_equal(
        by_text, [[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0]]
    )  # the padding (-1) is nobody's picture
    unnamed = np.array([-1, 1, 2, 0, 2])  # a picture drawn for no caption is nobody's
    assert not own_mask(candidates, unnamed, group)[0, 0]


def test_the_minimum_score_is_compared_in_float64() -> None:
    candidates = np.array([[0, 1], [1, 2]])
    score = np.array([[0.75, 0.5], [0.9, 0.5]], dtype=np.float32)
    just_above = 0.75 + 1e-9  # not a float32: a float32 comparison would round it down to 0.75
    pairs, _, _ = multi_image.first_flow(candidates, score, 3, 3, min_score=just_above)
    assert pairs.caption_row.tolist() == [1]  # caption 0 left: its best score is below the line
    pairs, _, _ = multi_image.first_flow(candidates, score, 3, 3, min_score=0.75)
    assert pairs.caption_row.tolist() == [0, 1]


def test_an_other_pass_without_any_allowed_candidate_gives_nothing() -> None:
    graph = multi_image_graph(seed=0)
    everything_is_own = np.ones(graph.candidates.shape, dtype=bool)
    rows, ranks = other_pairs(
        graph.candidates,
        graph.score,
        everything_is_own,
        0.0,
        0.1,
        graph.image_count,
        np.zeros(graph.captions, dtype=bool),
    )
    assert len(rows) == 0 and len(ranks) == 0
