"""The loss weight of a training pair: 5 x the SigLIP dot of the pair for curated data, PCM-Net's
CLIP score for the original data."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..data.feature_store import FeatureStore, RowArray, method_image_arrays
from ..data.pairs import Pairs
from ..models.loss import SCORE_SCALE

if TYPE_CHECKING:
    from ..registry import Loss

# PCM-Net's published CLIP score: 2.5 x cos(CLIP image, CLIP caption). The one definition of the
# 2.5 is ``models.loss.SCORE_SCALE``, the divisor the loss applies to every stored weight, so that
# the largest CLIP weight maps to 1.
CLIP_LOSS_SCALE = SCORE_SCALE
# SynC / PCM-Net curated data: loss weight = 5 x SigLIP dot of the pair
SIGLIP_LOSS_SCALE = 5.0
LOSS_CHUNK_ROWS = 4096  # pairs scored per gathered block (random rows: bounds the mapped pages)


def pair_dot(
    left: RowArray,
    left_rows: np.ndarray,
    right: RowArray,
    right_rows: np.ndarray,
    *,
    chunk: int = LOSS_CHUNK_ROWS,
    dtype: type = np.float32,
    cosine: bool = False,
    drop_cache: bool = False,
) -> np.ndarray:
    """Row-wise dot products (or cosines) of two gathered feature sets in bounded chunks.

    Gathered rows are cast to ``dtype`` before the product. Rows are gathered in the order of the
    pairs, so a pass touches almost every page of both files; the maps are therefore released
    after every chunk (the process does not end up holding both files), and with ``drop_cache``
    the files are dropped from the page cache at the end (the rows are not read again soon).
    """
    result = np.empty(len(left_rows), dtype=dtype)
    for start in range(0, len(left_rows), chunk):
        a = left.take(left_rows[start : start + chunk]).astype(dtype, copy=False)
        b = right.take(right_rows[start : start + chunk]).astype(dtype, copy=False)
        values = np.einsum("ij,ij->i", a, b)
        if cosine:
            values = values / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        result[start : start + len(a)] = values
        left.release()
        right.release()
    if drop_cache:
        left.release(drop_cache=True)
        right.release(drop_cache=True)
    return result


def pair_loss_weights(
    loss: Loss,
    pairs: Pairs,
    pool: FeatureStore,
    generated: FeatureStore | None,
    published: Path | None = None,
) -> np.ndarray:
    """The per-pair weight of PCM-Net's weighted label-smoothing loss (float64).

    ``loss`` is the method's registry loss (``pcmnet_clip`` or ``sync_siglip``); ``published`` the
    release's ``official_loss_scores.npy`` (row-aligned with the captions), used when it exists.
    """
    if loss == "pcmnet_clip":
        if published is not None and published.is_file():
            return np.load(published, mmap_mode="r")[pairs.caption_row].astype(np.float64)
        images = method_image_arrays(pool, generated, ("clip_global",))["clip_global"]
        cosine = pair_dot(
            images,
            pairs.image_row,
            pool["clip_text"],
            pairs.caption_row,
            dtype=np.float64,
            cosine=True,
        )
        return CLIP_LOSS_SCALE * cosine
    images = method_image_arrays(pool, generated, ("siglip_image",))["siglip_image"]
    dots = pair_dot(
        images, pairs.image_row, pool["siglip_text"], pairs.caption_row, drop_cache=True
    )
    return SIGLIP_LOSS_SCALE * dots.astype(np.float64)
