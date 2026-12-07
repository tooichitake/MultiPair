"""SigLIP2: the text and image embeddings used for retrieval and the loss weights."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from ..config import ModelsConfig
from ..data.loaders import image_loader
from ..data.prefetch import to_device
from ..utils.arrays import normalize_rows
from .cache import (
    TEXT_BATCH_SIZE,
    EncodingJob,
    cached_or_encode,
    snapshot_path,
    text_batches,
    write_rows,
)

SIGLIP_WIDTH = 768  # SigLIP2 text and image embedding width
IMAGE_BATCH_SIZE = 64  # images per forward pass: a speed setting, the vectors do not depend on it


def encode_siglip(
    texts: Sequence[str],
    image_paths: Sequence[str],
    *,
    job: EncodingJob,
    models: ModelsConfig,
    root: Path,
    device: str,
) -> dict[str, Path]:
    """L2-normalized FP32 SigLIP2 text and image embeddings (OpenCLIP, pinned local snapshot) of
    ``device``."""

    def encode(directory: Path) -> tuple[dict[str, Path], dict]:
        import open_clip

        path = snapshot_path(
            root / models.cache_directory, models.siglip_id, models.siglip_revision
        )
        name = f"local-dir:{path}"
        model, preprocess = open_clip.create_model_from_pretrained(
            name,
            device=device,
            precision="fp32",
            cache_dir=str(root / models.cache_directory),
        )
        tokenizer = open_clip.get_tokenizer(
            name, cache_dir=str(root / models.cache_directory), local_files_only=True
        )
        model.eval()

        def text_blocks(start: int) -> Iterator[np.ndarray]:
            for batch in text_batches(texts, start, TEXT_BATCH_SIZE):
                tokens = tokenizer(batch).to(device)
                values = model.encode_text(tokens, normalize=False).float().cpu().numpy()
                yield normalize_rows(values, strict=True)

        def image_blocks(start: int) -> Iterator[np.ndarray]:
            loader = image_loader(
                image_paths,
                preprocess,
                batch_size=IMAGE_BATCH_SIZE,
                start=start,
                num_workers=models.num_workers,
            )
            for pixels in loader:
                values = model.encode_image(to_device(pixels, device), normalize=False)
                yield normalize_rows(values.float().cpu().numpy(), strict=True)

        arrays = {}
        with torch.inference_mode():
            if texts:
                arrays["siglip_text"] = write_rows(
                    directory / "siglip_text.npy", (len(texts), SIGLIP_WIDTH), text_blocks
                )
            if image_paths:
                arrays["siglip_image"] = write_rows(
                    directory / "siglip_image.npy", (len(image_paths), SIGLIP_WIDTH), image_blocks
                )
        metadata = {
            "model": models.siglip_id,
            "revision": models.siglip_revision,
            "preprocess": repr(preprocess),
            "normalized": True,
        }
        return arrays, metadata

    return cached_or_encode(job, models, root, encode)
