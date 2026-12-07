"""Durable file writes and sharded record logs.

Every write goes to a temporary file in the destination directory, is fsynced, then renamed (or
hard-linked when the destination must not exist yet), and the directory entry is fsynced too.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np

JsonValue = Any


def fsync_directory(directory: Path | str) -> None:
    """Persist directory entries (renames and links) in addition to file bytes."""
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write(
    path: Path | str,
    data: bytes | Callable[[IO[bytes]], None],
    *,
    overwrite: bool = True,
    durable: bool = True,
    drop_cache: bool = False,
) -> Path:
    """Publish ``data`` (bytes, or a function writing to a binary stream) at ``path`` atomically.

    With ``overwrite=False`` an existing destination raises ``FileExistsError`` and is never
    touched. ``durable=False`` skips the file and directory fsyncs (transport files that only
    have to be complete when read, never committed records). ``drop_cache`` tells the kernel to
    drop the file's pages from the page cache once they are written out (large files that are
    not read again soon, such as checkpoints: the memory cgroup counts page cache).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if isinstance(data, (bytes, bytearray, memoryview)):
                stream.write(data)
            else:
                data(stream)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
            if drop_cache and durable and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        if durable:
            fsync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def json_dumps(value: JsonValue, *, indent: int | None = 2) -> str:
    return json.dumps(
        value, indent=indent, ensure_ascii=False, allow_nan=False, default=_json_default
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path | str, value: JsonValue) -> Path:
    return atomic_write(path, (json_dumps(value) + "\n").encode("utf-8"))


def read_json(path: Path | str) -> JsonValue:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hash_json(value: JsonValue) -> str:
    """SHA-256 of the canonical (sorted-key) JSON form of ``value``."""
    text = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_npy(path: Path | str, array: np.ndarray) -> Path:
    return atomic_write(path, lambda stream: np.save(stream, np.asarray(array), allow_pickle=False))


def save_npz(path: Path | str, *, compressed: bool = False, **arrays: np.ndarray) -> Path:
    """Uncompressed NPZ: members stay memory-mappable after extraction and load fast.

    ``compressed=True`` (deflate) is for tables that are read whole and never mapped, such as the
    per-image scores of a window; ``np.load`` reads both the same way."""
    save = np.savez_compressed if compressed else np.savez
    return atomic_write(path, lambda stream: save(stream, **arrays))


def load_npz(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_jsonl(
    path: Path | str,
    rows: Iterator[JsonValue] | list,
    *,
    durable: bool = True,
) -> int:
    """Stream rows to an atomically published JSONL file; returns the row count."""
    count = 0

    def write_rows(stream: IO[bytes]) -> None:
        nonlocal count
        for row in rows:
            stream.write((json_dumps(row, indent=None) + "\n").encode("utf-8"))
            count += 1

    atomic_write(path, write_rows, durable=durable)
    return count


def write_csv(path: Path | str, rows: list[dict[str, JsonValue]]) -> Path:
    """Publish ``rows`` as a CSV file atomically: one column per key of any row (first appearance
    orders them), a value missing from a row left empty, floats in their shortest exact form."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return atomic_write(path, text.getvalue().encode("utf-8"))


def link_or_copy(source: Path | str, target: Path | str) -> None:
    """``target`` as a hard link of ``source`` (no bytes copied, the inode is shared), else a copy
    when the two are on different file systems."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def read_jsonl(path: Path | str) -> Iterator[JsonValue]:
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class ShardedRecordWriter:
    """Append-only JSONL records published in immutable shards.

    Records are buffered in memory (bounded by ``rows_per_shard`` and ``max_buffer_bytes``) and
    committed as ``<prefix>-<index>.jsonl`` with one fsync per shard. A crash loses at most the
    uncommitted buffer; committed shards are never rewritten. ``committed_rows`` counts rows in
    committed shards, so a caller can resume after ``committed_rows`` records.

    ``<prefix>.rows.json`` records the shard and row counts after each commit, so a restart does
    not read every shard to count its rows; when it is missing or behind the shards (a crash
    between the two writes) the rows are counted.

    """

    def __init__(
        self,
        directory: Path | str,
        *,
        prefix: str = "part",
        rows_per_shard: int = 1024,
        max_buffer_bytes: int = 64 * 1024**2,
    ) -> None:
        if rows_per_shard < 1 or max_buffer_bytes < 1:
            raise ValueError("rows_per_shard and max_buffer_bytes must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix, self.rows_per_shard, self.max_buffer_bytes = (
            prefix,
            rows_per_shard,
            max_buffer_bytes,
        )
        self._buffer: list[bytes] = []
        self._buffer_bytes = 0
        shards = shard_paths(self.directory, prefix)
        self._next_shard = len(shards)
        self._index = self.directory / f"{prefix}.rows.json"
        index = read_json(self._index) if self._index.is_file() else {}
        if index.get("shards") == len(shards):
            self.committed_rows = int(index["rows"])
        else:
            self.committed_rows = sum(_count_lines(path) for path in shards)

    def append(self, record: JsonValue) -> None:
        line = (json_dumps(record, indent=None) + "\n").encode("utf-8")
        self._buffer.append(line)
        self._buffer_bytes += len(line)
        if len(self._buffer) >= self.rows_per_shard or self._buffer_bytes >= self.max_buffer_bytes:
            self.flush()

    def extend(self, records: list[JsonValue]) -> None:
        for record in records:
            self.append(record)

    def flush(self) -> None:
        if not self._buffer:
            return
        path = self.directory / f"{self.prefix}-{self._next_shard:06d}.jsonl"
        data = b"".join(self._buffer)
        atomic_write(path, data, overwrite=False)
        self.committed_rows += len(self._buffer)
        self._next_shard += 1
        write_json(self._index, {"shards": self._next_shard, "rows": self.committed_rows})
        self._buffer.clear()
        self._buffer_bytes = 0

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> ShardedRecordWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def shard_paths(directory: Path | str, prefix: str = "part") -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    paths = sorted(directory.glob(f"{prefix}-*.jsonl"), key=lambda path: path.name)
    for number, path in enumerate(paths):
        if path.name != f"{prefix}-{number:06d}.jsonl":
            raise ValueError(f"Shard sequence of {directory} has a gap at {path.name}")
    return paths


def read_records(directory: Path | str, prefix: str = "part") -> Iterator[JsonValue]:
    """Every committed record of a ``ShardedRecordWriter`` directory, in write order."""
    for path in shard_paths(directory, prefix):
        yield from read_jsonl(path)


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())
