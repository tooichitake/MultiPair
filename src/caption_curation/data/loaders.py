"""The DataLoader of the image-decoding encoders. The training pairs are read by
``direct.DirectLoader`` (dataset: ``datasets``; device prefetcher: ``prefetch``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..utils.memory import open_image_uncached

PREFETCH_FACTOR = 2  # batches each decoding worker prepares ahead (a speed setting)


def _initialize_worker(_worker_id: int) -> None:
    """Avoid nested CPU thread pools competing with decoding workers."""
    torch.set_num_threads(1)


class ImagePathDataset(Dataset):
    def __init__(
        self, paths: Iterable[str], start: int = 0, *, preserve_pil_mode: bool = False
    ) -> None:
        self.paths = np.asarray([str(path) for path in paths], dtype=np.str_)
        self.start = int(start)
        self.preserve_pil_mode = bool(preserve_pil_mode)

    def __len__(self) -> int:
        return len(self.paths) - self.start

    def __getitem__(self, index: int) -> Image.Image:
        with open_image_uncached(self.paths[self.start + index]) as source:
            return source.copy() if self.preserve_pil_mode else source.convert("RGB")


class ImageCollator:
    """Apply the caller's processor inside the decoding workers."""

    def __init__(self, processor: Callable, *, kind: str) -> None:
        if kind not in ("open_clip", "transformers"):
            raise ValueError("Unknown image processor kind")
        self.processor, self.kind = processor, kind

    def __call__(self, images: list) -> torch.Tensor:
        try:
            if self.kind == "open_clip":
                return torch.stack([self.processor(image) for image in images])
            return self.processor(images=images, return_tensors="pt")["pixel_values"]
        finally:
            for image in images:
                image.close()


def image_loader(
    paths: Iterable[str],
    processor: Callable,
    *,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int = PREFETCH_FACTOR,
    start: int = 0,
    kind: str = "open_clip",
) -> DataLoader:
    """A loader that reads the image files once, in order, from row ``start``; the decoding
    workers apply ``processor``. Batches are pinned whenever CUDA is available, and its workers
    exit with the pass."""
    dataset = ImagePathDataset(
        paths, start, preserve_pil_mode=getattr(processor, "preserve_pil_mode", False)
    )
    arguments = {
        "batch_size": batch_size,
        "shuffle": False,
        "collate_fn": ImageCollator(processor, kind=kind),
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),  # pinning needs CUDA (PyTorch warns on CPU)
        "worker_init_fn": _initialize_worker,
    }
    if num_workers:
        arguments["prefetch_factor"] = prefetch_factor
    # A private generator keeps worker seeding from consuming the model's global RNG.
    arguments["generator"] = torch.Generator().manual_seed(0)
    return DataLoader(dataset, **arguments)
