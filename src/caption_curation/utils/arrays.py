"""Small array helpers shared by the encoders and the metrics."""

from __future__ import annotations

import numpy as np

from .integrity import require

MIN_NORM = 1e-12  # rows below this norm are treated as zero rows (left at zero)


def normalize_rows(
    values: np.ndarray, *, dtype: np.dtype | type = np.float32, strict: bool = False
) -> np.ndarray:
    """Rows scaled to unit L2 norm in ``dtype``.

    ``strict`` (encoder outputs) stops on non-finite values or zero-norm rows; otherwise a zero row
    stays zero.
    """
    values = np.asarray(values, dtype=dtype)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if strict:
        require(
            bool(np.isfinite(values).all() and np.isfinite(norms).all() and (norms > 0).all()),
            "An encoder produced non-finite values or zero-norm rows",
            repair="Check the inputs and the GPU",
        )
        return values / norms
    return values / np.maximum(norms, MIN_NORM)
