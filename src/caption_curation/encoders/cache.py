"""The encoding jobs and their cache: the identity of a job, the cache directory it is found in,
the resumable row writer and the batching helpers every encoder shares."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config import ModelsConfig
from ..utils.env import snapshot_directory
from ..utils.integrity import EMPTY_SHA256, require
from ..utils.io import hash_json, read_json, write_json
from ..utils.resume import ChunkedArrayWriter

COMMIT_ROWS = 65536  # cursor commit cadence of the embedding arrays (rows)
# Texts per forward pass of the SigLIP2 and CLIP text encoders: a speed setting, the vectors do not
# depend on it.
TEXT_BATCH_SIZE = 256


def snapshot_path(cache_directory: Path, model_id: str, revision: str) -> Path:
    """Local snapshot directory of a pinned Hugging Face model (downloads are a separate tool)."""
    path = snapshot_directory(cache_directory, model_id, revision)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Pinned model {model_id}@{revision} is missing at {path}; run "
            "python tools/prepare_resources.py --only models"
        )
    return path


@dataclass(frozen=True)
class EncodingJob:
    """Scientific identity of one encoding (what changes the numbers).

    The field names and the empty-input digest default are part of the cache key and of the
    contract that earlier caches are matched by, so they never change.
    """

    kind: str  # siglip | clip_images | clip_text | sbert_text
    model: str
    revision: str
    text_count: int = 0
    text_order_sha256: str = EMPTY_SHA256
    image_count: int = 0
    pixels_order_sha256: str = EMPTY_SHA256

    @classmethod
    def texts(
        cls, kind: str, model: str, revision: str, count: int, order_sha256: str
    ) -> EncodingJob:
        """A text encoding of ``count`` captions with the ordered text digest ``order_sha256``."""
        return cls(kind, model, revision, text_count=count, text_order_sha256=order_sha256)

    @classmethod
    def images(
        cls, kind: str, model: str, revision: str, count: int, pixels_sha256: str
    ) -> EncodingJob:
        """An image encoding of ``count`` images with the ordered pixel digest ``pixels_sha256``."""
        return cls(kind, model, revision, image_count=count, pixels_order_sha256=pixels_sha256)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def key(self) -> str:
        # The prefix is part of every cache directory name written so far; it never changes.
        return "r18-" + hash_json(self.to_dict())[:40]


_MODEL_OF_KIND = {
    "siglip": "siglip",
    "clip_images": "clip",
    "clip_text": "clip",
    "sbert_text": "sbert",
}


def _pinned_model(models: ModelsConfig, kind: str) -> tuple[str, str]:
    family = _MODEL_OF_KIND[kind]
    return getattr(models, f"{family}_id"), getattr(models, f"{family}_revision")


def text_job(kind: str, models: ModelsConfig, count: int, order_sha256: str) -> EncodingJob:
    """The job of a text encoding (``clip_text``, ``sbert_text``) with its pinned model."""
    return EncodingJob.texts(kind, *_pinned_model(models, kind), count, order_sha256)


def image_job(kind: str, models: ModelsConfig, count: int, pixels_sha256: str) -> EncodingJob:
    """The job of an image-only encoding (``clip_images``, ``siglip``) with the pinned model of
    ``kind``; every image encoding of the pipeline is keyed through here, so the same pictures
    find the same cache whoever asks."""
    return EncodingJob.images(kind, *_pinned_model(models, kind), count, pixels_sha256)


def find_cache(feature_directory: Path, job: EncodingJob) -> Path | None:
    """The completed cache of ``job``, or None."""
    own = feature_directory / job.key
    if not (own / "ready.json").is_file():
        return None
    missing = [name for name, path in cached_arrays(own).items() if not path.is_file()]
    require(
        not missing,
        f"The encoder cache {own} is marked ready but lacks {missing}",
        repair=f"Delete {own} to encode it again",
    )
    return own


def cached_arrays(directory: Path) -> dict[str, Path]:
    """Array files of a completed cache (``ready.json``)."""
    return {
        name: directory / path
        for name, path in read_json(directory / "ready.json")["arrays"].items()
    }


def finish_encoding(
    directory: Path, job: EncodingJob, arrays: dict[str, Path], metadata: dict
) -> dict[str, Path]:
    write_json(
        directory / "ready.json",
        {
            "job": job.to_dict(),
            "arrays": {name: path.name for name, path in arrays.items()},
            "metadata": metadata,
        },
    )
    return arrays


def cached_or_encode(
    job: EncodingJob, models: ModelsConfig, root: Path, encode: Encode
) -> dict[str, Path]:
    """The cached arrays of ``job``, or ``encode(directory)`` -> (arrays, metadata) then the
    ``ready.json`` record. The encoder's model is released before the CUDA cache is emptied."""
    features = root / models.feature_cache_directory
    cache = find_cache(features, job)
    if cache is not None:
        return cached_arrays(cache)
    directory = features / job.key
    arrays, metadata = encode(directory)
    torch.cuda.empty_cache()
    return finish_encoding(directory, job, arrays, metadata)


def write_rows(
    path: Path, shape: tuple[int, ...], blocks: Callable[[int], Iterator[np.ndarray]]
) -> Path:
    """Fill a resumable FP32 array from ``blocks(first uncommitted row)``."""
    writer = ChunkedArrayWriter(path, shape, np.float32)
    start = writer.rows_done
    for block in blocks(start):
        writer.write(start, block)
        start += len(block)
        writer.commit_every(COMMIT_ROWS)
    writer.close()
    return writer.path


def text_batches(texts: Sequence[str], start: int, batch_size: int) -> Iterator[list[str]]:
    for begin in range(start, len(texts), batch_size):
        yield list(texts[begin : begin + batch_size])


Encode = Callable[[Path], tuple[dict[str, Path], dict]]
