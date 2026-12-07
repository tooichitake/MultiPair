"""The pilot: captions drawn uniformly at random, rendered first and used as the labelled sample.

The pilot is a uniform draw without replacement and does not depend on the render share, so a
larger share keeps the same pilot rows. Its renders are part of ``num_renders`` (the selector adds
``num_renders - pilot_size`` further captions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.integrity import require
from ..utils.memory import iter_blocks


def sample_pilot(corpus_size: int, size: int, seed: int) -> np.ndarray:
    """``size`` distinct caption rows, uniform over ``range(corpus_size)``, ascending (int64)."""
    require(
        0 < size <= corpus_size,
        f"A pilot of {size} captions cannot be drawn from {corpus_size}",
        repair="Lower selection.pilot_size or run on a larger source",
    )
    rows = np.random.default_rng(seed).choice(corpus_size, size, replace=False)
    return np.sort(rows).astype(np.int64)


def check_pilot(pilot: np.ndarray, corpus_size: int, num_renders: int) -> None:
    """The pilot is a set of valid rows and its renders fit inside ``num_renders``."""
    pilot = np.asarray(pilot)
    require(
        pilot.ndim == 1 and len(np.unique(pilot)) == len(pilot),
        "The pilot rows are not a set of distinct rows",
        repair="Draw the pilot again with selection.sample_pilot",
    )
    require(
        len(pilot) == 0 or (pilot.min() >= 0 and pilot.max() < corpus_size),
        "A pilot row lies outside the corpus",
        repair="Draw the pilot again with selection.sample_pilot",
    )
    require(
        len(pilot) <= num_renders,
        f"The pilot ({len(pilot)} renders) is larger than num_renders ({num_renders})",
        repair="Raise the share of the arm's recipe or lower [selection] pilot_size",
    )


# --------------------------------------------------------------------------------------------------
# The label of the pilot: the gain
# --------------------------------------------------------------------------------------------------


DEFAULT_CHUNK = 40_000


def cosine_rows(a: np.ndarray, b: np.ndarray, *, chunk_rows: int = DEFAULT_CHUNK) -> np.ndarray:
    """Row-wise cosine similarity of two ``[n, d]`` arrays as float32 (``[n]``)."""
    require(
        len(a) == len(b),
        f"Cosine of arrays with {len(a)} and {len(b)} rows",
        repair="Pass vectors of the same captions in the same order",
    )
    out = np.empty(len(a), dtype=np.float32)
    for (start, left), (_, right) in zip(
        iter_blocks(a, chunk_rows, np.float32), iter_blocks(b, chunk_rows, np.float32), strict=True
    ):
        with np.errstate(
            invalid="ignore", divide="ignore"
        ):  # a zero vector gives NaN, caught below
            out[start : start + len(left)] = (left * right).sum(1) / (
                np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            )
    return out


@dataclass(frozen=True)
class GainLabels:
    """``fit_sd`` and ``fit_render`` are the two cosines, ``gain`` their difference (float32)."""

    fit_sd: np.ndarray
    fit_render: np.ndarray
    gain: np.ndarray


def gain_labels(
    caption_vectors: np.ndarray,
    sd_vectors: np.ndarray,
    render_vectors: np.ndarray,
    *,
    chunk_rows: int = DEFAULT_CHUNK,
) -> GainLabels:
    """The gain of every caption: SigLIP2 cosine(caption, render) - cosine(caption, SD picture).

    The three arrays hold the pilot's rows in the same order (``caption_vectors`` and
    ``sd_vectors`` gathered at the pilot rows, ``render_vectors`` of the pilot's renders).
    """
    fit_sd = cosine_rows(caption_vectors, sd_vectors, chunk_rows=chunk_rows)
    fit_render = cosine_rows(caption_vectors, render_vectors, chunk_rows=chunk_rows)
    gain = fit_render - fit_sd
    require(
        bool(np.isfinite(gain).all()),
        "A gain label is not finite (an embedding is missing or has norm zero)",
        repair="Re-encode the pilot's pictures or captions (a zero vector is a failed encoder run)",
    )
    return GainLabels(fit_sd, fit_render, gain)
