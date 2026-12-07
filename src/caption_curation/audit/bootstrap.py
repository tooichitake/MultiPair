"""The caption bootstrap of the audit (``audit.summary``): a paired interval and a mean interval.

The unit is the rated caption. The resample indices come from
``np.random.default_rng(seed).integers`` in row-major order (drawn in blocks of 128 resamples; the
stream does not depend on the block size, so recorded intervals are reproduced exactly).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONFIDENCE = 0.95  # two-sided percentile interval of every bootstrap


@dataclass(frozen=True)
class PairedInterval:
    """Paired bootstrap of one difference."""

    mean: float
    ci_low: float
    ci_high: float
    p_value: float  # two-sided, centered bootstrap: (1 + #|d* - mean| >= |mean|) / (B + 1)


def _quantile_levels() -> list[float]:
    tail = round((1 - CONFIDENCE) / 2, 12)
    return [tail, round(1 - tail, 12)]


def bootstrap_means(
    values: np.ndarray,
    *,
    resamples: int,
    seed: int,
    max_chunk_bytes: int = 64 * 1024**2,
) -> np.ndarray:
    """Means of ``resamples`` caption resamples of each row of ``values`` (rows x captions).

    Every row uses the same resample indices. Indices are generated in blocks whose size is a
    multiple of 128 resamples and bounded by ``max_chunk_bytes``.
    """
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    captions = values.shape[1]
    block = max(128, (max_chunk_bytes // (8 * captions)) // 128 * 128)
    rng = np.random.default_rng(seed)
    draws = np.empty((values.shape[0], resamples))
    for start in range(0, resamples, block):
        size = min(block, resamples - start)
        indices = rng.integers(0, captions, size=(size, captions))
        for row in range(values.shape[0]):
            draws[row, start : start + size] = values[row][indices].mean(axis=1)
    return draws


def paired_bootstrap(
    differences: np.ndarray, *, resamples: int = 10000, seed: int = 1234
) -> PairedInterval:
    """Paired bootstrap of per-caption differences: the mean difference, its percentile interval
    and the two-sided p-value of the centered bootstrap."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Expected finite per-caption paired differences")
    draws = bootstrap_means(values, resamples=resamples, seed=seed)[0]
    mean = float(values.mean())
    low, high = np.quantile(draws, _quantile_levels())
    extreme = np.count_nonzero(np.abs(draws - mean) >= abs(mean))
    return PairedInterval(
        mean=mean,
        ci_low=float(low),
        ci_high=float(high),
        p_value=float((1 + extreme) / (resamples + 1)),
    )


def mean_interval(
    values: np.ndarray, *, resamples: int = 10000, seed: int = 1234
) -> tuple[float, float, float]:
    """(mean, lower, upper) caption-bootstrap interval of one method's mean per-caption score."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite per-caption values")
    draws = bootstrap_means(values, resamples=resamples, seed=seed)[0]
    low, high = np.quantile(draws, _quantile_levels())
    return float(values.mean()), float(low), float(high)
