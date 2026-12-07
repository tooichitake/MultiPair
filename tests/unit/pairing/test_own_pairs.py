"""The own pairs under duplicate texts: a picture reaches one caption, a kept caption stays covered.

Captions with exactly the same text list the same pictures, so without a cap a group of g such
captions gave each member every own picture of the group (g times the same text-picture pairs).
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN
from caption_curation.pairing.invariants import pair_invariants, require_invariants
from caption_curation.pairing.passes import own_pairs
from fakes.multi_image_graph import build, invariant_arguments, multi_image_graph, own_of
from fakes.twin_graph import twin_graph

SEEDS = tuple(range(10))


def brute_force(candidates, score, own, cut, is_source, is_first) -> list[tuple[int, int]]:
    """The rule of ``own_pairs`` written per picture with plain loops."""
    eligible = [
        (r, k)
        for r, k in itertools.product(range(candidates.shape[0]), range(candidates.shape[1]))
        if own[r, k] and score[r, k] >= cut
    ]
    forced = [rk for rk in eligible if is_first[rk]]
    taken_images = {candidates[rk] for rk in forced}
    chosen = set(forced)
    by_picture: dict[int, list[tuple[int, int]]] = {}
    for r, k in eligible:
        if (r, k) not in chosen and candidates[r, k] not in taken_images:
            by_picture.setdefault(int(candidates[r, k]), []).append((r, k))
    for options in by_picture.values():
        options.sort(key=lambda rk: (not is_source[rk], rk[0], rk[1]))
        chosen.add(options[0])
    return sorted(chosen)


@pytest.mark.parametrize("seed", range(25))
def test_own_pairs_match_a_per_picture_brute_force_on_random_inputs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows, width, images = int(rng.integers(1, 12)), int(rng.integers(1, 7)), 9
    candidates = np.stack([rng.permutation(images)[:width] for _ in range(rows)])
    score = np.round(rng.uniform(0.5, 1.0, size=candidates.shape), 1).astype(np.float32)
    own = rng.random(candidates.shape) < 0.6
    is_source = own & (rng.random(candidates.shape) < 0.4)
    is_first = np.zeros(candidates.shape, dtype=bool)
    is_first[np.arange(rows), rng.integers(0, width, size=rows)] = True
    is_first &= own  # a first-flow pick that is not own is no own pair
    cut = float(np.float32(0.7))  # a cut is a float32 value held as a float
    got = own_pairs(candidates, score, own, cut, is_source, is_first)
    expected = brute_force(candidates, score, own, cut, is_source, is_first)
    assert list(zip(*(a.tolist() for a in got), strict=True)) == expected


def test_a_picture_goes_to_its_source_then_to_the_lowest_row_and_never_twice() -> None:
    # three captions with the same text list the pictures drawn for each of them
    candidates = np.tile(np.array([[0, 1, 2]]), (3, 1))
    score = np.full((3, 3), 0.9, dtype=np.float32)
    own = np.ones((3, 3), dtype=bool)
    is_source = np.eye(3, dtype=bool)  # picture r was drawn for row r
    no_first = np.zeros((3, 3), dtype=bool)
    rows, ranks = own_pairs(candidates, score, own, 0.5, is_source, no_first)
    assert rows.tolist() == [0, 1, 2] and ranks.tolist() == [0, 1, 2]  # one each, not 3 x 3
    # the caption that drew picture 1 is not kept: its picture goes to the lowest kept row
    kept = np.array([0, 2])
    rows, ranks = own_pairs(
        candidates[kept], score[kept], own[kept], 0.5, is_source[kept], no_first[kept]
    )
    assert rows.tolist() == [0, 0, 1] and ranks.tolist() == [0, 1, 2]
    # a first-flow pair always stays, and the picture it uses is given to nobody else
    first = no_first.copy()
    first[1, 0] = True  # row 1's first-flow picture is picture 0, drawn for row 0
    rows, ranks = own_pairs(candidates, score, own, 0.5, is_source, first)
    assert list(zip(rows.tolist(), ranks.tolist(), strict=True)) == [(1, 0), (1, 1), (2, 2)]
    # below the cut nothing is a pair, whatever the flags say
    assert len(own_pairs(candidates, score, own, 0.95, is_source, no_first)[0]) == 0


@pytest.mark.parametrize("seed", range(6))
def test_distinct_texts_keep_every_own_candidate_at_the_cut(seed: int) -> None:
    graph = multi_image_graph(seed=seed, twin_groups=0)
    result = build(graph)
    own = own_of(graph)
    expected_rows, expected_ranks = np.nonzero(
        own[result.kept_rows] & (graph.score[result.kept_rows] >= result.cut_score)
    )
    mine = result.pairs.subset(result.pairs.role == ROLE_OWN)
    np.testing.assert_array_equal(mine.caption_row, result.kept_rows[expected_rows])
    np.testing.assert_array_equal(mine.rank, expected_ranks)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_group_of_twins_does_not_multiply_its_own_pairs(seed: int) -> None:
    graph = twin_graph(seed=seed)
    result = build(graph)
    own = own_of(graph)
    kept = result.kept_rows
    reaching = own[kept] & (graph.score[kept] >= result.cut_score)
    uncapped = int(reaching.sum())  # what every member taking every own picture would give
    mine = result.pairs.subset(result.pairs.role == ROLE_OWN)
    first_images = result.kept_pairs.image_row[
        own[result.kept_pairs.caption_row, result.kept_pairs.rank]
    ]
    distinct = len(np.unique(graph.candidates[kept][reaching]))
    assert len(mine) <= distinct + len(first_images)
    assert len(mine) <= uncapped
    # every own picture a kept caption lists at the cut is somebody's pair; none is given twice
    # except through a first-flow pair
    assert set(mine.image_row.tolist()) == set(graph.candidates[kept][reaching].tolist())
    extra = mine.image_row[~np.isin(mine.image_row, first_images)]
    assert len(np.unique(extra)) == len(extra)
    # per text group the own pairs do not grow with the square of its size
    for group in np.unique(graph.caption_group):
        members = np.flatnonzero(graph.caption_group == group)
        if len(members) < 4:
            continue
        kept_members = np.intersect1d(members, kept)
        taken = np.isin(mine.caption_row, kept_members).sum()
        assert taken <= 2 * len(members) + len(kept_members)  # SD picture + render each, + firsts


def test_twins_are_capped_somewhere_in_the_fuzz() -> None:
    capped = uncapped = 0
    for seed in SEEDS:
        graph = twin_graph(seed=seed)
        result = build(graph)
        own = own_of(graph)
        reaching = own[result.kept_rows] & (graph.score[result.kept_rows] >= result.cut_score)
        uncapped += int(reaching.sum())
        capped += int((result.pairs.role == ROLE_OWN).sum())
    assert capped < 0.75 * uncapped  # groups of up to 8 members: the cap removes the repeats


@pytest.mark.parametrize("seed", SEEDS)
def test_every_kept_caption_stays_covered_and_the_invariants_hold_with_twins(seed: int) -> None:
    graph = twin_graph(seed=seed)
    result = build(graph)
    checks = require_invariants(result.pairs, **invariant_arguments(graph, result))
    assert checks["every_retained_caption_has_a_pair"]
    assert checks["own_pictures_repeat_only_as_first_flow_pairs"]
    assert checks["other_pass_covers_every_caption_with_an_allowed_candidate"]
    assert set(result.pairs.caption_row.tolist()) == set(result.kept_rows.tolist())


def test_the_pictures_of_twins_stay_out_of_the_other_pass() -> None:
    graph = twin_graph(seed=2)
    result = build(graph)
    others = result.pairs.subset(result.pairs.role == ROLE_OTHER)
    twin_of = graph.caption_group[graph.drawn_for[others.image_row]]
    assert (twin_of != graph.caption_group[others.caption_row]).all()


def test_the_invariant_catches_a_picture_given_to_two_captions() -> None:
    graph = twin_graph(seed=0)
    result = build(graph)
    arguments = invariant_arguments(graph, result)
    pairs = result.pairs
    assert pair_invariants(pairs, **arguments)["own_pictures_repeat_only_as_first_flow_pairs"]
    # give a twin an own picture another kept twin already holds: a valid candidate, but a repeat
    first_images = result.kept_pairs.image_row
    for position in np.flatnonzero(
        (pairs.role == ROLE_OWN) & ~np.isin(pairs.image_row, first_images)
    ):
        image, row = int(pairs.image_row[position]), int(pairs.caption_row[position])
        group = graph.caption_group[row]
        for twin in np.setdiff1d(np.flatnonzero(graph.caption_group == group), [row]):
            if twin in result.kept_rows and (graph.candidates[twin] == image).any():
                break
        else:
            continue
        break
    else:
        pytest.fail("the fuzz graph has no shareable own picture")
    rank = int(np.flatnonzero(graph.candidates[twin] == image)[0])
    columns = {
        name: np.concatenate([getattr(pairs, name), [value]]).astype(getattr(pairs, name).dtype)
        for name, value in (
            ("caption_row", twin),
            ("image_row", image),
            ("rank", rank),
            ("score", graph.score[twin, rank]),
            ("origin", int(image >= graph.pool_images)),
            ("role", ROLE_OWN),
        )
    }
    repeated = dataclasses.replace(pairs, **columns)
    repeated = repeated.subset(np.lexsort((repeated.role, repeated.caption_row)))
    checks = pair_invariants(repeated, **arguments)
    assert checks["pairs_are_valid"] and checks["own_pairs_are_own_candidates"]
    assert not checks["own_pictures_repeat_only_as_first_flow_pairs"]
