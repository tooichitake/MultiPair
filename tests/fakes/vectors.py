"""Seeded vectors for tests: unit rows and CLIP-like feature arrays."""

from __future__ import annotations

import numpy as np

from caption_curation.data.feature_store import RowArray


def unit_rows(count: int, *, seed: int, dim: int = 512) -> np.ndarray:
    rows = np.random.default_rng(seed).standard_normal((count, dim)).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def features(count: int, *, seed: int = 3) -> RowArray:
    """CLIP-like vectors as the feature stores keep them: float16 [count, 512], norm about 10."""
    return RowArray.of((10.0 * unit_rows(count, seed=seed)).astype(np.float16))
