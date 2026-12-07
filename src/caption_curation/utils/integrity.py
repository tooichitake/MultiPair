"""Hash policy: identity differences warn, corruption and misalignment stop.

``warn_if_differs`` is for identity-only comparisons (code, configuration, notebooks, model
snapshots, library versions, upstream records). They are written to ``warnings.jsonl`` and the log
and never stop a run. ``IntegrityError`` is for real damage: a checkpoint that differs from its own
record, an image that differs from its receipt, arrays whose rows are not aligned. Its message
carries a repair hint.

Large files are never hashed on a normal start: ``fingerprint`` uses (device, inode, size, mtime)
and deliberately excludes ctime, which changes every time a hard link is created.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .io import json_dumps

logger = logging.getLogger(__name__)

_CHUNK = 8 * 1024 * 1024


class IntegrityError(RuntimeError):
    """A file or array is damaged or misaligned; the run must not continue on it."""

    def __init__(self, message: str, *, repair: str) -> None:
        super().__init__(f"{message}\nRepair: {repair}")
        self.repair = repair


def fingerprint(path: Path | str) -> dict[str, int]:
    """Cheap identity of a file that survives hard links: (dev, ino, size, mtime_ns)."""
    stat = Path(path).stat()
    return {
        "dev": stat.st_dev,
        "ino": stat.st_ino,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def sha256_file(path: Path | str) -> str:
    """Stream a file through SHA-256 and drop its pages from the page cache behind the read.

    Only for explicit verification and small files; the normal start path uses ``fingerprint``.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        descriptor, offset = stream.fileno(), 0
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(descriptor, offset, len(block), os.POSIX_FADV_DONTNEED)
            offset += len(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def ordered_strings_sha256(values: Iterable[str]) -> str:
    """SHA-256 of the UTF-8 strings in order, each followed by NUL.

    This is the ordered-input identity of the feature caches and token arrays (caption texts,
    caption IDs, per-file image SHA-256 strings); an empty sequence gives ``EMPTY_SHA256``.
    """
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def int64_sha256(values: Any) -> str:
    """SHA-256 of the values as a C-ordered little-endian int64 array (row sets, token ids)."""
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


class WarningLog:
    """Per-run sink for identity warnings (``warnings.jsonl`` beside the run receipt)."""

    _lock = threading.Lock()
    _path: Path | None = None

    @classmethod
    def bind(cls, path: Path | str | None) -> None:
        with cls._lock:
            cls._path = Path(path) if path is not None else None

    @classmethod
    def emit(cls, record: dict[str, Any]) -> None:
        record = {"time_unix": time.time(), **record}
        logger.warning("%s: %s", record.get("kind", "identity"), record.get("message", ""))
        with cls._lock:
            if cls._path is None:
                return
            cls._path.parent.mkdir(parents=True, exist_ok=True)
            with cls._path.open("a", encoding="utf-8") as stream:
                stream.write(json_dumps(record, indent=None) + "\n")


def warn(kind: str, message: str, **details: Any) -> None:
    WarningLog.emit({"kind": kind, "message": message, **details})


def warn_if_differs(
    kind: str, expected: Any, actual: Any, *, message: str = "", **details: Any
) -> bool:
    """Record a warning when an identity differs; return whether it matched. Never raises."""
    if expected == actual:
        return True
    warn(
        kind,
        message or f"{kind} differs from the recorded identity",
        expected=_shorten(expected),
        actual=_shorten(actual),
        **details,
    )
    return False


def require(condition: bool, message: str, *, repair: str) -> None:
    """Stop with an ``IntegrityError`` when ``condition`` is false (corruption or misalignment)."""
    if not condition:
        raise IntegrityError(message, repair=repair)


def _shorten(value: Any, limit: int = 2000) -> Any:
    text = json_dumps(value, indent=None) if not isinstance(value, str) else value
    return value if len(text) <= limit else text[:limit] + "..."
