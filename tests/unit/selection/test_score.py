"""The rank-sum score and the rankings."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.config import SelectionConfig
from caption_curation.selection.features import FeatureTable
from caption_curation.selection.score import (
    rank_sum_score,
    ranking,
    score_table,
)
from caption_curation.utils.integrity import IntegrityError

N = 500


def terms(seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.random(N), rng.normal(size=N), rng.random(N)


def test_the_score_rewards_a_poor_pool_a_large_predicted_gain_and_an_atypical_text() -> None:
    best, gain, near = terms()
    base = rank_sum_score(best, gain, near)
    row = 17
    worse_pool = best.copy()
    worse_pool[row] = -1.0  # the lowest best round trip of all
    assert rank_sum_score(worse_pool, gain, near)[row] > base[row]
    bigger_gain = gain.copy()
    bigger_gain[row] = 99.0
    assert rank_sum_score(best, bigger_gain, near)[row] > base[row]
    more_isolated = near.copy()
    more_isolated[row] = -1.0  # farthest from every centre
    assert rank_sum_score(best, gain, more_isolated)[row] > base[row]


def test_the_score_is_the_sum_of_three_unit_ranks_plus_a_tiny_jitter() -> None:
    best = np.array([0.9, 0.5, 0.7, 0.1])
    gain = np.array([0.0, 0.1, 0.2, 0.3])
    near = np.array([0.4, 0.3, 0.2, 0.1])
    score = rank_sum_score(best, gain, near)
    # ranks of -best: 1,3,2,4; of gain: 1,2,3,4; of -near: 1,2,3,4; the sums are 3, 7, 8, 12 (/ 4)
    np.testing.assert_allclose(score, np.array([3, 7, 8, 12]) / 4, atol=1e-8)


def test_tied_rows_are_ordered_by_the_fixed_jitter_not_by_position() -> None:
    flat = np.zeros(N)
    first = ranking(rank_sum_score(flat, flat, flat, tie_seed=9))
    again = ranking(rank_sum_score(flat, flat, flat, tie_seed=9))
    other = ranking(rank_sum_score(flat, flat, flat, tie_seed=10))
    assert (first == again).all()
    assert (first != other).any() and (first != np.arange(N)).any()


def test_a_ranking_is_a_permutation_with_the_best_score_first() -> None:
    score = rank_sum_score(*terms())
    order = ranking(score)
    assert sorted(order.tolist()) == list(range(N))
    assert (np.diff(score[order]) <= 0).all()


def test_the_score_of_a_table_reads_the_two_named_columns() -> None:
    best, gain, near = terms()
    names = ("sd_best_rt", "sigtext_near_centroid", "other")
    values = np.stack([best, near, np.zeros(N)], axis=1).astype(np.float32)
    config = SelectionConfig()
    from_table = score_table(FeatureTable(names, values), gain, config)
    direct = rank_sum_score(
        values[:, 0], gain, values[:, 1], tie_seed=config.tie_seed, tie_scale=config.tie_scale
    )
    np.testing.assert_array_equal(from_table, direct)


def test_the_three_terms_must_describe_the_same_captions() -> None:
    with pytest.raises(IntegrityError, match="different lengths"):
        rank_sum_score(np.zeros(5), np.zeros(5), np.zeros(4))


def test_a_random_ranking_is_a_seeded_permutation_whose_prefixes_are_nested() -> None:
    from caption_curation.selection.score import random_ranking

    order = random_ranking(1_000, 11)
    assert sorted(order.tolist()) == list(range(1_000))
    assert (random_ranking(1_000, 11) == order).all()
    assert (random_ranking(1_000, 12) != order).any()
    assert order.dtype == np.int64
    # a share is a prefix: the 5 % set is inside the 10 % set
    assert set(order[:50].tolist()) < set(order[:100].tolist())
    # it is not the identity (nor close to it): a fixed seed makes it reproducible, not ordered
    assert abs(np.corrcoef(order, np.arange(1_000))[0, 1]) < 0.2


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("term", [0, 1, 2])
def test_a_non_finite_term_stops_the_score_instead_of_a_silent_order(term: int, bad: float) -> None:
    terms_ = list(terms())
    terms_[term] = terms_[term].copy()
    terms_[term][7] = bad
    with pytest.raises(IntegrityError, match="not finite"):
        rank_sum_score(*terms_)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_score_stops_the_ranking(bad: float) -> None:
    score = rank_sum_score(*terms())
    score[3] = bad
    with pytest.raises(IntegrityError, match="not finite"):
        ranking(score)
    score[:] = np.nan  # the all-NaN score used to give the identity order
    with pytest.raises(IntegrityError, match="not finite"):
        ranking(score)
    assert sorted(ranking(rank_sum_score(*terms())).tolist()) == list(range(N))
