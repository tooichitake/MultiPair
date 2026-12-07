"""How often the pool's pictures are used: use counts, entropy, Gini and the reuse statistics of
a set of pairs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def image_use_counts(image_rows: np.ndarray, num_images: int | None = None) -> np.ndarray:
    """Pairs per image row (length ``num_images`` when given, else max row + 1)."""
    rows = np.asarray(image_rows, dtype=np.int64)
    if rows.size and rows.min() < 0:
        raise ValueError("Image rows must be nonnegative (drop unpaired captions first)")
    if num_images is not None and rows.size and rows.max() >= num_images:
        raise ValueError(f"Image row {rows.max()} outside a pool of {num_images} images")
    return np.bincount(rows, minlength=num_images or 0)


def use_entropy(counts: np.ndarray) -> float:
    """Shannon entropy (nats) of a count distribution, summed in row order (0 for no counts).

    exp of it is the effective number of items: the number of equally used items it equals.
    """
    counts = np.asarray(counts, dtype=np.float64)
    positive = counts[counts > 0]
    if positive.size == 0:
        return 0.0
    share = positive / positive.sum()
    return float(-(share * np.log(share)).sum())


def gini(values: np.ndarray) -> float:
    """Gini coefficient of nonnegative values (0 = all equal, towards 1 = one item takes all)."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    total = values.sum()
    if values.size == 0 or total == 0:
        return 0.0
    ranks = np.arange(1, values.size + 1, dtype=np.float64)
    return float(np.sum((2 * ranks - values.size - 1) * values) / (values.size * total))


@dataclass
class ReuseStatistics:
    """Image-use distribution of one pairing.

    ``histogram[k]`` is the number of images used by exactly ``k`` pairs (``k = 0`` is counted only
    when the pool size is known). ``survival_images[k-1]`` is the share of used images with at
    least ``k`` pairs and ``survival_pairs[k-1]`` the share of pairs on such images.
    """

    pairs: int
    unique_images: int
    pool_images: int | None
    max_reuse: int
    entropy_nats: float
    effective_images: float
    images_used_once_share: float
    gini_used: float
    gini_pool: float | None
    top_share: dict[float, float]
    pairs_on_images_used_at_least: dict[int, float]
    histogram: np.ndarray
    survival_images: np.ndarray
    survival_pairs: np.ndarray

    def summary(self) -> dict[str, Any]:
        """Scalar fields as a JSON-ready dict (arrays left out)."""
        return {
            "pairs": self.pairs,
            "unique_images": self.unique_images,
            "pool_images": self.pool_images,
            "max_reuse": self.max_reuse,
            "entropy_nats": self.entropy_nats,
            "effective_images": self.effective_images,
            "images_used_once_share": self.images_used_once_share,
            "gini_used": self.gini_used,
            "gini_pool": self.gini_pool,
            **{f"top_{fraction:g}_share": value for fraction, value in self.top_share.items()},
            **{
                f"pairs_on_images_used_at_least_{k}": value
                for k, value in self.pairs_on_images_used_at_least.items()
            },
        }

    def histogram_dict(self) -> dict[str, int]:
        """Nonzero histogram bins as {"pairs per image": images} (string keys, JSON-ready)."""
        return {str(k): int(v) for k, v in enumerate(self.histogram) if v}


def reuse_statistics(
    image_rows: np.ndarray,
    *,
    num_images: int | None = None,
    top_fractions: Sequence[float] = (0.001, 0.01, 0.05, 0.1),
    thresholds: Sequence[int] = (2, 3, 5, 10, 20, 50, 100),
) -> ReuseStatistics:
    """Image reuse of the pairs ``image_rows`` (one entry per retained pair).

    The top-k% share counts the pairs on the ``max(1, round(k * unique images))`` most used images
    (k relative to used images, not the pool). The entropy is summed in image-row order.
    """
    counts = image_use_counts(image_rows, num_images)
    used = counts[counts > 0]
    pairs = int(used.sum())
    if pairs == 0:
        raise ValueError("A pairing without pairs has no reuse statistics")
    ordered = np.sort(used)[::-1]
    share = ordered / pairs
    top_share = {}
    for fraction in top_fractions:
        top = int(max(1, round(fraction * len(ordered))))
        top_share[float(fraction)] = float(share[:top].sum())
    histogram = np.bincount(counts if num_images is not None else used)
    at_least_images = np.cumsum(histogram[::-1])[::-1]  # images with use >= k, k = 0..max
    weighted = np.cumsum((histogram * np.arange(len(histogram)))[::-1])[::-1]
    survival_images = at_least_images[1:] / len(used)
    survival_pairs = weighted[1:] / pairs
    entropy = use_entropy(used)
    return ReuseStatistics(
        pairs=pairs,
        unique_images=len(used),
        pool_images=num_images,
        max_reuse=int(ordered[0]),
        entropy_nats=entropy,
        effective_images=float(np.exp(entropy)),
        images_used_once_share=float(np.count_nonzero(used == 1) / len(used)),
        gini_used=gini(used),
        gini_pool=gini(counts) if num_images is not None else None,
        top_share=top_share,
        pairs_on_images_used_at_least={
            int(k): float(survival_pairs[k - 1]) if k <= len(survival_pairs) else 0.0
            for k in thresholds
        },
        histogram=histogram,
        survival_images=survival_images,
        survival_pairs=survival_pairs,
    )
