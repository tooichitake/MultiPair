"""The control constructions of the sampling question: fewer pictures of other captions (the
method's pairs without those of the later passes) and ``one_image`` (the method's pairs with every
pair of a caption replaced by the caption's best pair)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from caption_curation.assignment import masked_flow
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.pairing.construction import NUM_OTHER_PICTURES
from caption_curation.pairing.invariants import (
    collapse_invariants,
    pair_invariants,
    require_invariants,
)
from caption_curation.pairing.passes import one_image_pairs, other_pairs
from caption_curation.pairing.result import PairingResult
from caption_curation.utils.integrity import IntegrityError
from fakes.multi_image_graph import (
    MultiImageGraph,
    build,
    invariant_arguments,
    multi_image_graph,
    own_of,
)

SEEDS = (0, 1, 2, 3)
COLUMNS = ("caption_row", "image_row", "rank", "score", "origin", "role")
COLLAPSE_CHECKS = (
    "collapsed_pairs_are_valid",
    "collapse_keeps_the_caption_of_every_pair",
    "every_caption_has_one_picture",
    "every_pair_is_the_best_pair_of_its_caption",
)


def big_graph(seed: int) -> MultiImageGraph:
    return multi_image_graph(captions=300, width=12, renders=60, seed=seed)


def keys(pairs: Pairs) -> set[tuple[int, int]]:
    return set(zip(pairs.caption_row.tolist(), pairs.image_row.tolist(), strict=True))


def same_columns(ours: Pairs, theirs: Pairs) -> bool:
    return all(np.array_equal(getattr(ours, name), getattr(theirs, name)) for name in COLUMNS)


def pass_keys(graph: MultiImageGraph, result: PairingResult) -> list[set[tuple[int, int]]]:
    """The (caption, picture) pairs each pass of the other pictures gives in the method, by pass:
    the passes run one at a time, each over what the earlier ones left."""
    kept = result.kept_rows
    own = own_of(graph)[kept]
    owners = np.isin(kept, result.pairs.caption_row[result.pairs.role == ROLE_OWN])
    given: list[set[tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()
    for passes in range(1, NUM_OTHER_PICTURES + 1):
        rows, ranks = other_pairs(
            graph.candidates[kept],
            graph.score[kept],
            own,
            result.cut_score,
            result.reuse_weight,
            graph.image_count,
            ~owners,
            passes,
        )
        images = graph.candidates[kept][rows, ranks]
        upto = set(zip(kept[rows].tolist(), images.tolist(), strict=True))
        given.append(upto - seen)
        seen = upto
    return given


# ---- fewer pictures of other captions -----------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_fewer_other_pictures_change_nothing_before_the_passes(seed: int) -> None:
    graph = big_graph(seed)
    method = build(graph)
    assert method.other_pictures == NUM_OTHER_PICTURES == 3  # the default is the method's count
    for count in (1, 2):
        control = build(graph, other_pictures=count)
        assert control.other_pictures == count and control.construction == "multi_image"
        assert control.reuse_weight == method.reuse_weight  # the Kneedle weight of the same graph
        assert [p.weight for p in control.points] == [p.weight for p in method.points]
        assert (control.min_score, control.cut_score, control.keep_count) == (
            method.min_score,
            method.cut_score,
            method.keep_count,
        )
        for name in ("first_pairs", "kept_pairs"):
            ours, theirs = getattr(control, name), getattr(method, name)
            assert all(np.array_equal(getattr(ours, c), getattr(theirs, c)) for c in COLUMNS[:5])
        np.testing.assert_array_equal(control.kept_rows, method.kept_rows)
        own = control.pairs.subset(control.pairs.role == ROLE_OWN)
        assert same_columns(own, method.pairs.subset(method.pairs.role == ROLE_OWN))
        assert control.collapsed_from is None


@pytest.mark.parametrize("seed", SEEDS)
def test_the_pairs_of_fewer_passes_are_the_methods_pairs_without_the_later_passes(
    seed: int,
) -> None:
    graph = big_graph(seed)
    method = build(graph)
    first, second, third = pass_keys(graph, method)
    assert first and second and third  # every pass gives pictures on this graph
    others = keys(method.pairs.subset(method.pairs.role == ROLE_OTHER))
    assert others == first | second | third and len(others) == len(first | second | third)
    method_key = list(
        zip(method.pairs.caption_row.tolist(), method.pairs.image_row.tolist(), strict=True)
    )
    for count, left_out in ((2, third), (1, second | third)):
        control = build(graph, other_pictures=count)
        assert keys(control.pairs) == keys(method.pairs) - left_out
        # the very rows of the method's file, in its order, with every column
        stay = np.array([key not in left_out for key in method_key])
        assert same_columns(control.pairs, method.pairs.subset(stay))
        assert len(control.pairs) == len(method.pairs) - len(left_out)
    # a pass never reads a later one: the passes of a shorter run are the first of a longer run
    assert keys(build(graph, other_pictures=1).pairs) < keys(build(graph, other_pictures=2).pairs)


def test_the_flows_of_the_other_pictures_are_as_many_as_the_recipe_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = multi_image_graph(seed=2)
    calls = []
    place = masked_flow.place
    monkeypatch.setattr(masked_flow, "place", lambda *a, **k: calls.append(1) or place(*a, **k))
    for count in (1, 2, 3):
        calls.clear()
        result = build(graph, other_pictures=count)
        assert len(calls) == len(result.points) + count


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("count", [1, 2])
def test_the_invariants_hold_with_the_count_of_the_recipe_and_only_with_it(
    seed: int, count: int
) -> None:
    graph = big_graph(seed)
    control = build(graph, other_pictures=count)
    arguments = invariant_arguments(graph, control)
    assert arguments["other_pictures"] == count
    checks = require_invariants(control.pairs, **arguments)
    assert len(checks) == 17 and all(checks.values())  # the checks of the method, none more
    per_caption = np.bincount(control.pairs.caption_row[control.pairs.role == ROLE_OTHER])
    assert per_caption.max() == count
    # the pairs of a shorter run do not pass for the method's, nor the method's for a shorter run
    cover = "other_pass_covers_every_caption_with_an_allowed_candidate"
    assert not pair_invariants(control.pairs, **{**arguments, "other_pictures": 3})[cover]
    method = build(graph)
    limit = "at_most_the_other_pictures_per_caption"
    wrong = {**invariant_arguments(graph, method), "other_pictures": count}
    assert not pair_invariants(method.pairs, **wrong)[limit]
    with pytest.raises(IntegrityError, match=limit):
        require_invariants(method.pairs, **wrong)


@pytest.mark.parametrize("count", [1, 2])
def test_the_summary_counts_the_pictures_of_the_shorter_run(count: int) -> None:
    graph = big_graph(0)
    method, control = build(graph), build(graph, other_pictures=count)
    summary = control.summary
    assert summary.construction == "multi_image" and summary.reuse_weight_searched is True
    assert summary.own_pairs == method.summary.own_pairs
    assert summary.other_pairs < method.summary.other_pairs
    assert summary.pairs == summary.own_pairs + summary.other_pairs == len(control.pairs)
    assert summary.captions_with_pairs == method.summary.captions_with_pairs
    histogram = summary.pictures_per_caption
    assert sum(int(size) * captions for size, captions in histogram.items()) == summary.pairs


# ---- one image per caption ----------------------------------------------------------------------


def hand_pairs() -> Pairs:
    """Caption 0: two pairs at the best score, another caption's picture (lower image row) and an
    own one; caption 1: two other pictures at one score; caption 2: another caption's picture
    beats the own one; caption 5: one pair."""
    return Pairs(
        np.array([0, 0, 0, 1, 1, 2, 2, 5], dtype=np.int32),
        np.array([7, 1, 5, 9, 4, 3, 8, 6], dtype=np.int64),
        np.array([2, 0, 1, 3, 4, 0, 5, 1], dtype=np.int16),
        np.array([0.9, 0.8, 0.9, 0.9, 0.9, 0.7, 0.95, 0.6], dtype=np.float32),
        np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.int8),
        np.array([1, 1, 2, 2, 2, 1, 2, 2], dtype=np.int8),
    )


def test_the_best_pair_is_the_highest_score_then_own_then_the_lower_image_row() -> None:
    collapsed = one_image_pairs(hand_pairs())
    assert collapsed.caption_row.tolist() == [0, 0, 0, 1, 1, 2, 2, 5]  # as often as before
    # caption 0: the own picture 7 wins the tie against picture 5 of another caption, although 5 is
    # the lower row; caption 1: the lower row of two other pictures; caption 2: the higher score
    assert collapsed.image_row.tolist() == [7, 7, 7, 4, 4, 8, 8, 6]
    assert collapsed.rank.tolist() == [2, 2, 2, 4, 4, 5, 5, 1]  # the columns of the best pair
    assert collapsed.score.tolist() == pytest.approx([0.9] * 5 + [0.95, 0.95, 0.6])
    assert collapsed.origin.tolist() == [1, 1, 1, 0, 0, 1, 1, 0]
    assert collapsed.role.tolist() == [1, 1, 1, 2, 2, 2, 2, 2]
    assert collapsed.caption_row.dtype == np.int32 and collapsed.score.dtype == np.float32
    checks = collapse_invariants(collapsed, hand_pairs(), captions=6, image_count=10)
    assert tuple(checks) == COLLAPSE_CHECKS and all(checks.values())
    # the order of a caption's pairs does not decide: any order gives the same best pair
    order = np.array([2, 1, 0, 4, 3, 6, 5, 7])
    reordered = one_image_pairs(hand_pairs().subset(order))
    assert reordered.image_row.tolist() == collapsed.image_row.tolist()
    with pytest.raises(IntegrityError, match="no roles"):
        one_image_pairs(dataclasses.replace(hand_pairs(), role=None))


@pytest.mark.parametrize("seed", SEEDS)
def test_one_image_is_the_methods_pairs_with_the_best_pair_of_every_caption(seed: int) -> None:
    graph = big_graph(seed)
    method, control = build(graph), build(graph, "one_image")
    assert control.construction == "one_image" and control.other_pictures == 3
    assert same_columns(control.collapsed_from, method.pairs)  # the method's pairs, then collapsed
    assert control.reuse_weight == method.reuse_weight and control.cut_score == method.cut_score
    np.testing.assert_array_equal(control.kept_rows, method.kept_rows)
    pairs = control.pairs
    # as many pairs of every caption: the captions are sampled as often as in the method
    np.testing.assert_array_equal(pairs.caption_row, method.pairs.caption_row)
    assert len(pairs) == len(method.pairs) > len(control.kept_rows)
    best: dict[int, tuple] = {}
    for row, image, rank, score, origin, role in zip(
        *(getattr(method.pairs, name).tolist() for name in COLUMNS), strict=True
    ):
        candidate = (-score, role, image, rank, origin)
        best[row] = min(best.get(row, candidate), candidate)
    for row, image, rank, score, origin, role in zip(
        *(getattr(pairs, name).tolist() for name in COLUMNS), strict=True
    ):
        assert (-score, role, image, rank, origin) == best[row]
    assert keys(pairs) <= keys(method.pairs) and len(keys(pairs)) == len(control.kept_rows)
    # an own picture is not always the best pair: the collapse reads the score first
    assert {ROLE_OWN, ROLE_OTHER} <= set(pairs.role.tolist())


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariants_of_one_image_are_the_methods_and_those_of_the_collapse(seed: int) -> None:
    graph = big_graph(seed)
    control = build(graph, "one_image")
    arguments = invariant_arguments(graph, control)
    checks = require_invariants(control.pairs, **arguments)
    method = build(graph)
    of_the_method = pair_invariants(method.pairs, **invariant_arguments(graph, method))
    assert tuple(checks) == (*of_the_method, *COLLAPSE_CHECKS) and len(checks) == 17 + 4
    assert all(checks.values())
    with pytest.raises(ValueError, match="need the pairs it collapsed"):
        pair_invariants(control.pairs, **{**arguments, "collapsed_from": None})


def test_the_collapse_checks_catch_pairs_that_are_not_the_collapse() -> None:
    graph = big_graph(1)
    control = build(graph, "one_image")
    arguments = invariant_arguments(graph, control)
    pairs, source = control.pairs, control.collapsed_from

    def checks_of(broken: Pairs) -> dict[str, bool]:
        return pair_invariants(broken, **arguments)

    # the method's pairs themselves: several pictures per caption
    uncollapsed = checks_of(source)
    assert not uncollapsed["collapsed_pairs_are_valid"]
    assert not uncollapsed["every_caption_has_one_picture"]
    assert not uncollapsed["every_pair_is_the_best_pair_of_its_caption"]
    assert uncollapsed["collapse_keeps_the_caption_of_every_pair"]
    # one row less: a caption is sampled less often than in the method
    counts = np.bincount(pairs.caption_row)
    several = int(np.flatnonzero(counts >= 2)[0])
    first_row = int(np.flatnonzero(pairs.caption_row == several)[0])
    dropped = pairs.subset(np.arange(len(pairs)) != first_row)
    assert not checks_of(dropped)["collapse_keeps_the_caption_of_every_pair"]
    assert checks_of(dropped)["every_caption_has_one_picture"]
    # one picture per caption, but not the best pair of the caption
    at = np.flatnonzero(source.caption_row == several)
    other = int(
        at[source.image_row[at] != pairs.image_row[at[0]]][0]
    )  # a pair that is not the best
    here = pairs.caption_row == several
    second = Pairs(
        *(
            np.where(here, getattr(source, name)[other], getattr(pairs, name)).astype(
                getattr(pairs, name).dtype
            )
            for name in COLUMNS
        )
    )
    swapped = checks_of(second)
    assert swapped["collapsed_pairs_are_valid"] and swapped["every_caption_has_one_picture"]
    assert not swapped["every_pair_is_the_best_pair_of_its_caption"]
    with pytest.raises(IntegrityError, match="every_pair_is_the_best_pair_of_its_caption"):
        require_invariants(second, **arguments)
    # a broken pair of the method under the collapse is caught by the method's checks
    lowered = dataclasses.replace(source, score=source.score.copy())
    lowered.score[0] = np.float32(control.cut_score - 0.01)
    assert not pair_invariants(pairs, **{**arguments, "collapsed_from": lowered})[
        "every_pair_reaches_the_cut_and_the_minimum_score"
    ]


def test_repeated_pairs_are_the_layout_of_one_image_and_of_nothing_else() -> None:
    graph = big_graph(2)
    method, control = build(graph), build(graph, "one_image")
    size = (graph.captions, graph.image_count)
    control.pairs.validate(*size, repeated=True)
    with pytest.raises(IntegrityError, match="same picture in two pairs"):
        control.pairs.validate(*size)  # every reader of another arm refuses a repeated pair
    method.pairs.validate(*size)
    with pytest.raises(IntegrityError, match="two different pairs"):
        method.pairs.validate(*size, repeated=True)  # and a one-picture arm several pictures
    for construction in ("multi_image", "multi_image_no_reuse", "argmax"):
        pairs = build(graph, construction).pairs
        assert len(keys(pairs)) == len(pairs)  # no other construction repeats a pair
    # the repeated layout still refuses what every layout refuses
    unordered = control.pairs.subset(np.arange(len(control.pairs))[::-1])
    with pytest.raises(IntegrityError, match="ascending"):
        unordered.validate(*size, repeated=True)


def test_the_summary_of_one_image_counts_one_picture_and_the_methods_samples() -> None:
    graph = big_graph(3)
    method, control = build(graph).summary, build(graph, "one_image").summary
    assert control.construction == "one_image"
    assert control.pairs == method.pairs
    assert control.captions_with_pairs == method.captions_with_pairs
    assert control.pictures_per_caption == {"1": method.captions_with_pairs}
    assert len(method.pictures_per_caption) > 1  # the method's captions have several pictures
    assert control.own_pairs + control.other_pairs == control.pairs  # samples by role
    assert control.reuse_weight == method.reuse_weight and control.cut_score == method.cut_score
    assert control.effective_images < method.effective_images  # fewer pictures carry the samples


def test_one_image_collapses_whatever_the_number_of_other_pictures() -> None:
    graph = big_graph(0)
    shorter = build(graph, other_pictures=2)
    control = build(graph, "one_image", other_pictures=2)
    assert same_columns(control.collapsed_from, shorter.pairs)
    assert same_columns(control.pairs, one_image_pairs(shorter.pairs))
    assert all(require_invariants(control.pairs, **invariant_arguments(graph, control)).values())
