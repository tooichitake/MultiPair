"""all-MiniLM-L6-v2: the sentence embeddings of the round-trip score."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from ..config import ModelsConfig
from ..utils.arrays import normalize_rows
from .cache import (
    EncodingJob,
    cached_or_encode,
    snapshot_path,
    text_batches,
    write_rows,
)

SBERT_WIDTH = 384  # all-MiniLM-L6-v2 sentence embedding width
BATCH_SIZE = 512  # texts per forward pass: a speed setting, the vectors do not depend on it


def encode_sbert(
    texts: Sequence[str], *, job: EncodingJob, models: ModelsConfig, root: Path, device: str
) -> dict[str, Path]:
    """all-MiniLM-L6-v2 on ``device``: unnormalized ``model.encode`` output, then FP32 NumPy L2
    normalization."""

    def encode(directory: Path) -> tuple[dict[str, Path], dict]:
        from sentence_transformers import SentenceTransformer

        path = snapshot_path(root / models.cache_directory, models.sbert_id, models.sbert_revision)
        model = SentenceTransformer(str(path), device=device, local_files_only=True).eval()
        batch_size = BATCH_SIZE

        def blocks(start: int) -> Iterator[np.ndarray]:
            for batch in text_batches(texts, start, batch_size):
                values = model.encode(
                    batch,
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                ).astype(np.float32)
                yield normalize_rows(values, strict=True)

        array = write_rows(directory / "sbert_text.npy", (len(texts), SBERT_WIDTH), blocks)
        return {"sbert_text": array}, {"model": models.sbert_id, "revision": models.sbert_revision}

    return cached_or_encode(job, models, root, encode)
