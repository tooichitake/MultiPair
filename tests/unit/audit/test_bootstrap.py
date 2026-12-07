"""The caption bootstrap of the audit against a reference copy of its arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.audit.bootstrap import (
    bootstrap_means,
    mean_interval,
    paired_bootstrap,
)


def reference_paired_interval(values, *, resamples, seed):
    """The paired interval written out in the reference form: the draws of one rng in blocks of
    128 resamples, the percentile interval and the centered p-value."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    image_delta = values.mean(axis=0)
    draws = np.empty(resamples)
    for start in range(0, resamples, 128):
        size = min(128, resamples - start)
        indices = rng.integers(0, len(image_delta), size=(size, len(image_delta)))
        draws[start : start + size] = image_delta[indices].mean(axis=1)
    mean = float(image_delta.mean())
    return {
        "mean": mean,
        "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "p_value": float(
            (1 + np.count_nonzero(np.abs(draws - mean) >= abs(mean))) / (resamples + 1)
        ),
    }


@pytest.mark.parametrize("size", [501, 1000, 257])
def test_bootstrap_reproduces_the_reference_exactly(size):
    values = np.random.default_rng(5).normal(0.01, 0.3, size=size)
    reference = reference_paired_interval(np.atleast_2d(values), resamples=1000, seed=1234)
    interval = paired_bootstrap(values, resamples=1000, seed=1234)
    assert interval.mean == reference["mean"]
    assert [interval.ci_low, interval.ci_high] == reference["ci"]
    assert interval.p_value == reference["p_value"]


def test_block_size_does_not_change_the_resamples():
    values = np.random.default_rng(1).normal(size=777)
    tiny = bootstrap_means(values, resamples=1000, seed=9, max_chunk_bytes=1)
    large = bootstrap_means(values, resamples=1000, seed=9, max_chunk_bytes=1 << 30)
    assert np.array_equal(tiny, large)


def test_zero_difference_has_p_one_and_degenerate_interval():
    interval = paired_bootstrap(np.zeros(50), resamples=200, seed=0)
    assert interval.p_value == 1.0
    assert (interval.ci_low, interval.ci_high) == (0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap(np.asarray([np.nan, 1.0]))
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros((2, 5)))  # one difference per caption, not a seed matrix


def test_clear_effect_is_significant():
    values = np.random.default_rng(3).normal(0.5, 0.1, size=400)
    interval = paired_bootstrap(values, resamples=2000, seed=1)
    assert interval.p_value == pytest.approx(1 / 2001)
    assert interval.ci_low < 0.5 < interval.ci_high


def test_mean_interval():
    values = np.random.default_rng(4).normal(1.0, 0.2, size=300)
    mean, low, high = mean_interval(values, resamples=1000, seed=2)
    assert low < mean < high
    assert mean == pytest.approx(values.mean())
