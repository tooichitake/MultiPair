"""Feature-space diversity and realism of an image set, sample-based, chunked and bounded in
memory: Vendi score, mean pairwise cosine distance, Frechet distance and precision / recall /
density / coverage (Naeem et al. 2020) against real-image features.

These are proxies: they describe the feature distribution, not what the pictures show.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..data.feature_store import RowArray
from ..utils.arrays import normalize_rows

Features = np.ndarray | RowArray


def sample_rows(total: int, size: int, *, seed: int) -> np.ndarray:
    """``min(size, total)`` distinct rows drawn uniformly with a seeded generator."""
    return np.random.default_rng(seed).choice(total, size=min(size, total), replace=False)


def iter_feature_blocks(
    features: Features,
    rows: np.ndarray | None = None,
    *,
    chunk_rows: int = 8192,
    normalize: bool = True,
) -> Iterator[np.ndarray]:
    """float64 blocks of ``features`` (or of ``features[rows]``, read in ascending row order).

    Duplicated rows are kept, so a pair-weighted multiset of images is measured as a multiset.
    """
    if rows is None:
        for start in range(0, len(features), chunk_rows):
            yield prepared_block(features[start : start + chunk_rows], normalize)
        return
    ordered = np.sort(np.asarray(rows, dtype=np.int64))
    for start in range(0, len(ordered), chunk_rows):
        yield prepared_block(features[ordered[start : start + chunk_rows]], normalize)


def prepared_block(block: np.ndarray, normalize: bool) -> np.ndarray:
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 2:
        raise ValueError(f"Expected a 2-D feature block, got shape {block.shape}")
    return normalize_rows(block, dtype=np.float64) if normalize else block


@dataclass(frozen=True)
class FeatureMoments:
    """Count, mean and (ddof = 1) covariance of a feature set, accumulated in float64."""

    count: int
    mean: np.ndarray
    covariance: np.ndarray
    gram: np.ndarray  # sum of outer products x x^T (d x d)


def feature_moments(
    features: Features,
    rows: np.ndarray | None = None,
    *,
    chunk_rows: int = 8192,
    normalize: bool = True,
) -> FeatureMoments:
    """Streaming first and second moments (memory O(d^2), any number of rows)."""
    total, gram, count = None, None, 0
    for block in iter_feature_blocks(features, rows, chunk_rows=chunk_rows, normalize=normalize):
        if total is None:
            total = np.zeros(block.shape[1])
            gram = np.zeros((block.shape[1], block.shape[1]))
        total += block.sum(axis=0)
        gram += block.T @ block
        count += len(block)
    if count < 2:
        raise ValueError("Feature moments need at least two rows")
    mean = total / count
    covariance = (gram - count * np.outer(mean, mean)) / (count - 1)
    return FeatureMoments(count, mean, covariance, gram)


def frechet_distance(first: FeatureMoments, second: FeatureMoments) -> float:
    """Frechet distance of two Gaussians fitted to the feature sets (FID formula)."""
    from scipy import linalg

    root = linalg.sqrtm(first.covariance @ second.covariance)
    root = np.real(root)
    difference = first.mean - second.mean
    return float(
        difference @ difference
        + np.trace(first.covariance)
        + np.trace(second.covariance)
        - 2 * np.trace(root)
    )


def vendi_from_moments(moments: FeatureMoments) -> float:
    """Vendi score with the cosine kernel K = X X^T / n.

    The nonzero eigenvalues of X X^T / n equal those of the d x d matrix X^T X / n, so the score
    of any number of rows needs only the streamed Gram matrix.
    """
    eigenvalues = np.clip(np.linalg.eigvalsh(moments.gram / moments.count), 0, None)
    eigenvalues = eigenvalues[eigenvalues > 0]
    return float(np.exp(-(eigenvalues * np.log(eigenvalues)).sum()))


def mean_pairwise_cosine_distance(moments: FeatureMoments) -> float:
    """1 - mean over all ordered pairs (self-pairs included) of x_i . x_j, for normalized rows."""
    total = moments.mean * moments.count
    return float(1.0 - (total @ total) / moments.count**2)


def _distances(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    squared = (
        np.einsum("ij,ij->i", first, first)[:, None]
        + np.einsum("ij,ij->i", second, second)[None, :]
        - 2.0 * first @ second.T
    )
    return np.sqrt(np.maximum(squared, 0.0))


def nearest_neighbour_radius(points: np.ndarray, k: int, *, chunk_rows: int = 1024) -> np.ndarray:
    """Distance of every point to its k-th nearest other point (exact, chunked)."""
    if len(points) <= k:
        raise ValueError(f"Need more than k = {k} points, got {len(points)}")
    radius = np.empty(len(points))
    for start in range(0, len(points), chunk_rows):
        block = _distances(points[start : start + chunk_rows], points)
        # Column k of the partially sorted row skips the point itself (distance 0 at position 0).
        radius[start : start + len(block)] = np.partition(block, k, axis=1)[:, k]
    return radius


def precision_recall_density_coverage(
    real: np.ndarray,
    fake: np.ndarray,
    *,
    k: int = 5,
    chunk_rows: int = 1024,
    normalize: bool = True,
) -> dict[str, float]:
    """PRDC of ``fake`` features against ``real`` ones with k-NN balls (Naeem et al. 2020).

    precision: share of fake points inside some real k-NN ball; recall: share of real points
    inside some fake k-NN ball; density: mean number of real balls containing a fake point / k;
    coverage: share of real balls containing at least one fake point. Exact distances, computed in
    blocks of ``chunk_rows`` rows (memory ``chunk_rows x max(len(real), len(fake))`` floats).
    """
    real, fake = prepared_block(real, normalize), prepared_block(fake, normalize)
    real_radius = nearest_neighbour_radius(real, k, chunk_rows=chunk_rows)
    fake_radius = nearest_neighbour_radius(fake, k, chunk_rows=chunk_rows)
    inside_any, inside_count = 0, 0.0
    nearest_fake = np.full(len(real), np.inf)
    for start in range(0, len(fake), chunk_rows):
        block = _distances(fake[start : start + chunk_rows], real)
        inside = block <= real_radius[None, :]
        inside_any += int(inside.any(axis=1).sum())
        inside_count += float(inside.sum())
        nearest_fake = np.minimum(nearest_fake, block.min(axis=0))
    recalled = 0
    for start in range(0, len(real), chunk_rows):
        block = _distances(real[start : start + chunk_rows], fake)
        recalled += int((block <= fake_radius[None, :]).any(axis=1).sum())
    return {
        "precision": inside_any / len(fake),
        "recall": recalled / len(real),
        "density": inside_count / (k * len(fake)),
        "coverage": float(np.mean(nearest_fake <= real_radius)),
    }
