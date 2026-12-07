"""The priority render set of the selector ``priority`` (``selection.priority``): the pilot, a
poorly matched group of captions the SD pool serves worst and the long captions, each in the learned
order."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.data.pairs import kept_count
from caption_curation.selection.pilot import sample_pilot
from caption_curation.selection.priority import (
    PRIORITY_GROUPS,
    long_caption_class,
    poor_match_pool,
    priority_selection,
)
from caption_curation.utils.integrity import IntegrityError

N = 600
PILOT = 40


def texts_with_words(counts: np.ndarray) -> list[str]:
    return [" ".join(["w"] * int(count)) for count in counts]


def corpus(seed: int = 0) -> dict:
    """A learned order, a pilot, caption texts and best round-trip scores of ``N`` captions."""
    rng = np.random.default_rng(seed)
    return {
        "order": rng.permutation(N).astype(np.int64),  # [N], best first
        "pilot_rows": sample_pilot(N, PILOT, seed),  # [PILOT]
        "texts": texts_with_words(rng.integers(1, 25, size=N)),
        "best_round_trip": rng.random(N),  # [N]
    }


# ---- the long-caption class ---------------------------------------------------------------------


def threshold_by_scan(words: np.ndarray, share: float) -> int:
    """The rule written as a scan: the largest word count that still leaves ``share`` of the
    captions in the class."""
    return max(k for k in range(1, int(words.max()) + 1) if (words >= k).mean() >= share)


@pytest.mark.parametrize("share", [0.05, 0.2, 0.24, 0.4, 0.5, 0.9, 1.0])
def test_the_class_is_the_captions_above_the_largest_count_that_keeps_the_share(
    share: float,
) -> None:
    rng = np.random.default_rng(3)
    words = rng.integers(1, 40, size=2_000)
    min_words, is_long = long_caption_class(texts_with_words(words), share)
    assert min_words == threshold_by_scan(words, share)
    np.testing.assert_array_equal(is_long, words >= min_words)
    assert is_long.mean() >= share  # the class holds at least the share ...
    assert (words >= min_words + 1).mean() < share  # ... and one word more would lose it


def test_words_are_the_runs_between_whitespace_and_nothing_is_normalised() -> None:
    texts = ["a man, riding", "a  man\triding\n", "5:35 &  bar", "Don't", "t-shirt", ""]
    # 3, 3, 3, 1, 1, 0 words: the punctuation stays attached, a lone "&" is a word
    min_words, is_long = long_caption_class(texts, 0.5)
    assert min_words == 3
    assert is_long.tolist() == [True, True, True, False, False, False]


@pytest.mark.parametrize("texts", [[], ["", "", ""]])
def test_a_source_without_any_word_has_no_class(texts: list[str]) -> None:
    with pytest.raises(IntegrityError):
        long_caption_class(texts, 0.4)


@pytest.mark.parametrize("share", [0.0, -0.1, 1.5])
def test_a_share_outside_zero_one_is_refused(share: float) -> None:
    with pytest.raises(IntegrityError):
        long_caption_class(["a b", "c"], share)


# ---- the poorly matched pool ---------------------------------------------------------------------


def test_the_poor_match_pool_is_the_lowest_scored_rows() -> None:
    best = np.random.default_rng(1).random(N)
    for pool_share in (0.0, 0.01, 0.135, 1.0):
        pool = poor_match_pool(best, pool_share)
        count = round(pool_share * N)
        assert pool.dtype == np.bool_ and pool.shape == (N,) and pool.sum() == count
        np.testing.assert_array_equal(
            np.flatnonzero(pool), np.sort(np.argsort(best, kind="stable")[:count])
        )
    pool = poor_match_pool(best, 0.135)
    assert best[pool].max() <= best[~pool].min()


def test_equal_scores_are_in_the_pool_in_row_order() -> None:
    best = np.array([0.5, 0.5, 0.9, 0.5, 0.1, 0.5])
    assert np.flatnonzero(poor_match_pool(best, 0.5)).tolist() == [0, 1, 4]  # round(3.0) = 3
    assert np.flatnonzero(poor_match_pool(best, 2 / 3)).tolist() == [0, 1, 3, 4]


@pytest.mark.parametrize(
    "best", [np.array([0.5, np.nan]), np.array([np.inf, 0.1]), np.array([]), np.ones((2, 2))]
)
def test_a_missing_or_non_finite_score_is_refused(best: np.ndarray) -> None:
    with pytest.raises(IntegrityError):
        poor_match_pool(best, 0.5)


@pytest.mark.parametrize("pool_share", [-0.1, 1.2])
def test_a_pool_share_that_does_not_fit_is_refused(pool_share: float) -> None:
    with pytest.raises(IntegrityError):
        poor_match_pool(np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), pool_share)


# ---- the groups ----------------------------------------------------------------------------------


def priority(
    inputs: dict, share: float = 0.4, poor_match_share: float = 0.05, pool_share: float = 0.2
):
    return priority_selection(
        **inputs, share=share, poor_match_share=poor_match_share, poor_match_pool_share=pool_share
    )


def reference(inputs: dict, selection) -> np.ndarray:
    """The rule written group by group on the classes the selection reports: fill the budget with
    the pilot, then the first untaken rows of the learned order in each group's class."""
    order, pilot = inputs["order"], inputs["pilot_rows"]
    num_renders = kept_count(N, 0.4)
    taken = np.zeros(N, dtype=bool)
    taken[pilot] = True
    chosen, left = [pilot], num_renders - len(pilot)
    # the reference still fills from a fourth group, everyone; the rest group left the code in
    # 5877782 and the three groups of the code must fill the count by themselves
    everyone = np.ones(N, dtype=bool)
    for mask, limit in (
        (selection.in_poor_match_pool, selection.poor_match_count),
        (selection.is_long, N),
        (everyone, N),
    ):
        rows = order[mask[order] & ~taken[order]][: min(limit, left)]
        taken[rows] = True
        chosen.append(rows)
        left -= len(rows)
    return np.unique(np.concatenate(chosen))


def test_the_set_holds_exactly_the_count_once_each_with_the_pilot() -> None:
    inputs = corpus()
    selection = priority(inputs)
    rows = selection.rows
    assert rows.dtype == np.int64 and rows.shape == (kept_count(N, 0.4),)
    assert len(np.unique(rows)) == len(rows)
    np.testing.assert_array_equal(rows[:PILOT], np.sort(inputs["pilot_rows"]))
    np.testing.assert_array_equal(np.sort(rows), reference(inputs, selection))
    assert selection.sizes() == {group: len(getattr(selection, group)) for group in PRIORITY_GROUPS}
    assert sum(selection.sizes().values()) == len(rows)


def test_the_groups_follow_the_priority_order_and_the_learned_order() -> None:
    inputs = corpus(2)
    order, pilot = inputs["order"], inputs["pilot_rows"]
    selection = priority(inputs, share=0.5, poor_match_share=0.05, pool_share=0.25)
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)  # the position of every caption in the learned order
    is_pilot = np.isin(np.arange(N), pilot)
    np.testing.assert_array_equal(selection.pilot, np.sort(pilot))
    for name in ("poor_match", "long_captions"):
        group = getattr(selection, name)
        assert (np.diff(rank[group]) > 0).all(), name  # the learned order inside a group
        assert not is_pilot[group].any(), name
    # the poorly matched group: the first captions of the pool in the learned order, outside the
    # pilot
    core = selection.poor_match
    pool_others = order[selection.in_poor_match_pool[order] & ~is_pilot[order]]
    assert selection.poor_match_count == round(0.05 * N) == len(core)
    np.testing.assert_array_equal(core, pool_others[: len(core)])
    # the long captions: the rest of the class, a pool caption beyond the core among them
    in_core = np.isin(np.arange(N), core)
    long_others = selection.is_long & ~is_pilot & ~in_core
    assert np.isin(selection.long_captions, np.flatnonzero(long_others)).all()
    assert (selection.in_poor_match_pool[selection.long_captions]).any()


def test_the_class_share_is_the_render_share() -> None:
    inputs = corpus(4)
    for share in (0.2, 0.4, 0.6):
        selection = priority(inputs, share=share)
        min_words, is_long = long_caption_class(inputs["texts"], share)
        assert selection.min_words == min_words
        np.testing.assert_array_equal(selection.is_long, is_long)
        assert len(selection.rows) == kept_count(N, share)


def test_the_long_captions_always_fill_the_count() -> None:
    """The long class holds at least the render share, so the three groups fill the count for any
    pilot, any poorly matched group (also one larger than the budget) and any share."""
    for seed in range(4):
        inputs = corpus(seed)
        for share in (0.1, 0.3, 0.5, 0.9):
            for poor_match_share in (0.0, 0.05, 0.5, 1.0):
                selection = priority(
                    inputs, share=share, poor_match_share=poor_match_share, pool_share=0.6
                )
                assert len(selection.rows) == kept_count(N, share)
                assert len(np.unique(selection.rows)) == len(selection.rows)


def test_at_share_one_the_class_and_the_set_are_every_caption() -> None:
    """Rendering everything: the long-caption class is the whole source (its word count is the
    shortest caption's), the count is N and the set is every caption once, the pilot and the
    poorly matched group first, the learned order after them."""
    inputs = corpus(1)
    selection = priority(inputs, share=1.0)
    words = np.array([len(text.split()) for text in inputs["texts"]])
    assert selection.min_words == words.min() and selection.is_long.all()
    assert selection.rows.dtype == np.int64 and len(selection.rows) == N
    assert sorted(selection.rows.tolist()) == list(range(N))
    taken = np.concatenate([selection.pilot, selection.poor_match])
    rest = inputs["order"][~np.isin(inputs["order"], taken)]
    np.testing.assert_array_equal(selection.long_captions, rest)
    # the first two groups are those of any smaller share
    smaller = priority(inputs, share=0.4)
    np.testing.assert_array_equal(selection.rows[: len(taken)], smaller.rows[: len(taken)])


def test_the_poor_match_is_rendered_before_any_long_caption() -> None:
    """A pool caption that is not long and sits late in the learned order is still rendered when
    the count is far too small for the long captions."""
    order = np.arange(100, dtype=np.int64)  # the learned order is the row order
    pilot = np.array([0, 1], dtype=np.int64)
    best = np.full(100, 0.9)
    best[[1, 60, 70, 80, 90]] = [0.1, 0.2, 0.3, 0.4, 0.5]  # the pool of 5: row 1 is in the pilot
    words = np.full(100, 3)
    words[2:50] = 12  # the long captions: rows 2 to 49
    selection = priority_selection(
        order,
        pilot,
        texts_with_words(words),
        best,
        share=0.1,
        poor_match_share=0.03,
        poor_match_pool_share=0.05,
    )
    assert selection.rows.tolist() == [0, 1, 60, 70, 80, 2, 3, 4, 5, 6]
    assert {group: getattr(selection, group).tolist() for group in PRIORITY_GROUPS} == {
        "pilot": [0, 1],
        "poor_match": [60, 70, 80],
        "long_captions": [2, 3, 4, 5, 6],
    }
    assert selection.min_words == 12 and selection.poor_match_count == 3
    # a count that cuts the core itself: a prefix of the core and nothing after it
    cut = priority_selection(
        order,
        pilot,
        texts_with_words(words),
        best,
        share=0.04,
        poor_match_share=0.03,
        poor_match_pool_share=0.05,
    )
    assert cut.poor_match.tolist() == [60, 70] and not len(cut.long_captions)


def test_without_a_core_and_a_pool_the_long_captions_follow_the_learned_order() -> None:
    inputs = corpus(3)
    selection = priority(inputs, share=0.3, poor_match_share=0.0, pool_share=0.0)
    assert len(selection.poor_match) == 0
    others = inputs["order"][~np.isin(inputs["order"], inputs["pilot_rows"])]
    long_others = others[selection.is_long[others]][: kept_count(N, 0.3) - PILOT]
    np.testing.assert_array_equal(selection.long_captions, long_others)
    assert len(selection.rows) == kept_count(N, 0.3)


def test_the_inputs_are_not_changed() -> None:
    inputs = corpus(4)
    before = {key: np.copy(value) for key, value in inputs.items()}
    priority(inputs)
    for key, value in inputs.items():
        np.testing.assert_array_equal(np.asarray(value), before[key], err_msg=key)


@pytest.mark.parametrize(
    "change",
    [
        {"share": PILOT / N / 2},  # the pilot does not fit
        {"poor_match_share": -0.1},
        {"poor_match_share": 1.5},
        {"pool_share": 1.5},
        {"best_round_trip": np.zeros(N - 1)},
        {"texts": ["a b"] * (N - 1)},
        {"pilot_rows": np.array([3, 3])},
        {"pilot_rows": np.array([N])},
        {"order": np.zeros(N, dtype=np.int64)},  # no permutation
    ],
)
def test_broken_inputs_are_refused(change: dict) -> None:
    arguments = {**corpus(5), "share": 0.4, "poor_match_share": 0.05, "pool_share": 0.2, **change}
    with pytest.raises(IntegrityError):
        priority_selection(
            arguments["order"],
            arguments["pilot_rows"],
            arguments["texts"],
            arguments["best_round_trip"],
            share=arguments["share"],
            poor_match_share=arguments["poor_match_share"],
            poor_match_pool_share=arguments["pool_share"],
        )
