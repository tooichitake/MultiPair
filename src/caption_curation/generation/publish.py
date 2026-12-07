"""JPEG publication of generated images: the canonical encoding, the atomic write and the
publisher that overlaps the next forward call."""

from __future__ import annotations

import errno
import io
import logging
import os
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils import env
from ..utils.integrity import sha256_bytes
from ..utils.io import fsync_directory
from .ledger import SlotLedger
from .recipes import (
    JPEG_QUALITY,
    JPEG_SUBSAMPLING,
    GenerationSettings,
)

logger = logging.getLogger(__name__)

# I/O error, no space left, read-only file system: the disk fails the job, not the caption.
DISK_ERRNOS = frozenset({errno.EIO, errno.ENOSPC, errno.EROFS})

# Disk space reserved per image still to be written (RGBA pixels plus the file system's overhead).
DISK_OVERHEAD_BYTES = 4096

JPEG_THREADS = 4  # PIL encoding, decoding and fsync release the GIL


def encode_jpeg(image: Any) -> bytes:
    """The canonical JPEG bytes of a PIL image (RGB, quality 95, 4:4:4)."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise ValueError("Generator did not return PIL image pixels")
    buffer = io.BytesIO()
    image.convert("RGB").save(
        buffer, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING
    )
    return buffer.getvalue()


def publish_jpeg(image: Any, path: Path) -> bytes:
    """Write the canonical JPEG to a temporary file, reopen it, then link it into place.

    Returns the published bytes (their SHA-256 is the image hash; the file is never hashed again).
    The caller fsyncs the directory once for its batch before recording the outcomes.
    """
    from PIL import Image

    data = encode_jpeg(image)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".jpg", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        with Image.open(temporary) as persisted:
            persisted.load()
            if persisted.mode != "RGB" or persisted.size != image.size:
                raise ValueError("Canonical generated JPEG pixels are invalid")
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return data


def is_fatal(error: BaseException) -> bool:
    """A backend, compiler, memory or disk fault stops the job; it is never booked per caption.

    Interruptions (KeyboardInterrupt, SystemExit) are fatal too. Anything else (a bad prompt, an
    unexpected per-batch ValueError) fails the batch's slots and the job continues.
    """
    text = str(error).lower()
    compiler = type(error).__module__.startswith(
        ("torch._dynamo", "torch._inductor", "triton")
    ) or any(word in text for word in ("dynamo", "inductor", "triton", "torch.compile"))
    disk = isinstance(error, OSError) and getattr(error, "errno", None) in DISK_ERRNOS
    return (
        not isinstance(error, Exception)
        or isinstance(error, (MemoryError, TypeError))
        or compiler
        or disk
        or any(word in text for word in ("cuda", "cublas", "cudnn"))
    )


@dataclass
class _Publication:
    rows: list[dict]
    started: float
    outcomes: list[dict] = field(default_factory=list)
    error: BaseException | None = None


def _publish_one(
    row: dict, image: Any, flagged: bool | None, settings: GenerationSettings, root: Path
) -> dict:
    """Outcome fields of one image; a ValueError/AttributeError fails only this slot."""
    try:
        if flagged:
            raise ValueError("Pinned pipeline safety check rejected generated pixels")
        if image.size != (settings.width, settings.height):
            raise ValueError("Generated image dimensions differ from frozen settings")
        data = publish_jpeg(image, env.resolve(root, row["path"]))
    except (ValueError, AttributeError) as error:
        return {"status": "failed", "error_type": type(error).__name__, "error": str(error)}
    return {
        "status": "complete",
        "path": row["path"],
        "sha256": sha256_bytes(data),
        "width": settings.width,
        "height": settings.height,
    }


def _publish_batch(
    rows: list[dict],
    images: list[Any],
    safety: Sequence[bool] | None,
    *,
    pool: ThreadPoolExecutor,
    settings: GenerationSettings,
    root: Path,
    started: float,
    forward_seconds: float,
) -> _Publication:
    """Publish CPU-only PIL outputs (never calls Torch or the pipeline), results in row order.

    Any error other than a per-image ValueError/AttributeError stops the batch and is returned
    with the outcomes published before it, so the owner can settle the rest.
    """
    publication = _Publication(rows, started)
    flags = [None if safety is None else bool(flag) for flag in (safety or [None] * len(rows))]
    futures = [
        pool.submit(_publish_one, row, image, flag, settings, root)
        for row, image, flag in zip(rows, images, flags, strict=True)
    ]
    try:
        for row, flag, future in zip(rows, flags, futures, strict=True):
            outcome = future.result()
            publication.outcomes.append(
                {
                    "slot": row["slot"],
                    "key": row["key"],
                    **outcome,
                    "seconds": time.perf_counter() - started,
                    "batch_seconds": forward_seconds,
                    "nsfw": flag,
                    "finished_unix": time.time(),
                    "recovered": False,
                    "uncertain": False,
                }
            )
    except BaseException as error:
        publication.error = error
        for future in futures:
            future.cancel()
        wait(futures)  # images still being written are linked before the owner settles the rest
    finally:
        fsync_directory(Path(env.resolve(root, rows[0]["path"])).parent)
    return publication


class Publisher:
    """JPEG publication into the ledger, optionally overlapping the next forward call.

    With ``overlap`` one batch at a time is published on a background thread (only the owning
    thread touches the ledger); otherwise ``submit`` publishes and records before it returns.
    """

    def __init__(self, ledger: SlotLedger, overlap: bool) -> None:
        self.ledger = ledger
        self._pool = ThreadPoolExecutor(JPEG_THREADS, thread_name_prefix="generation-jpeg")
        self._writer = (
            ThreadPoolExecutor(1, thread_name_prefix="generation-publish") if overlap else None
        )
        self._pending: Future | None = None
        self.pending_rows = 0

    def submit(self, rows: list[dict], images: list[Any], safety: Any, **arguments: Any) -> None:
        if self._pending is not None:
            raise RuntimeError("A generation publication batch is already pending")
        arguments = {"pool": self._pool, **arguments}
        if self._writer is None:
            self._finish(_publish_batch(rows, images, safety, **arguments))
            return
        self._pending = self._writer.submit(_publish_batch, rows, images, safety, **arguments)
        self.pending_rows = len(rows)

    def ready(self) -> bool:
        return self._pending is not None and self._pending.done()

    def collect(self) -> None:
        """Join the pending batch (if any) and record its outcomes."""
        if self._pending is None:
            return
        future, self._pending, self.pending_rows = self._pending, None, 0
        self._finish(future.result())

    def _finish(self, publication: _Publication) -> None:
        """Record the outcomes; settle the rest of the batch after a publication error."""
        self.ledger.record(publication.outcomes)
        if publication.error is None:
            return
        self.ledger.settle_unfinished(publication.rows, publication.error, publication.started)
        if is_fatal(publication.error):
            raise publication.error
        logger.warning("Generation publication error (slots failed): %s", publication.error)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.shutdown(wait=True)
        self._pool.shutdown(wait=True)
