"""A small ``Pairs`` built from rows, pictures, origin and role."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from caption_curation.data.pairs import Pairs


def make_pairs(
    caption_rows: Sequence[int],
    image_rows: Sequence[int],
    origin: Sequence[int],
    role: Sequence[int] | None = None,
) -> Pairs:
    """Pairs of rank 0 and score 0 (no role column when ``role`` is None)."""
    count = len(caption_rows)
    return Pairs(
        np.asarray(caption_rows, dtype=np.int32),
        np.asarray(image_rows, dtype=np.int64),
        np.zeros(count, np.int16),
        np.zeros(count, np.float32),
        np.asarray(origin, dtype=np.int8),
        None if role is None else np.asarray(role, dtype=np.int8),
    )
