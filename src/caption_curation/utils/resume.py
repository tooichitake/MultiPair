"""Resumable outputs: a durable cursor committed only after the data it describes is on disk.

One mechanism serves the image and text encoders and the SynC retrieval: write rows, fsync
the data, then atomically publish the cursor. On restart everything below the cursor is trusted
and everything above it is recomputed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .integrity import require
from .io import read_json, write_json
from .memory import release_mapping


class ResumeCursor:
    """A small JSON state file published atomically (``rows`` plus free-form fields)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.state: dict[str, Any] = read_json(self.path) if self.path.is_file() else {}

    def get(self, key: str, default: Any = 0) -> Any:
        return self.state.get(key, default)

    def commit(self, **values: Any) -> None:
        self.state.update(values)
        write_json(self.path, self.state)


class ChunkedArrayWriter:
    """Fill a preallocated ``.npy`` memmap row by row with a durable row cursor.

    ``rows_done`` is the committed prefix. ``write(start, block)`` must continue at ``rows_done``;
    ``commit()`` flushes and fsyncs the array, then publishes the cursor; ``commit_every(rows)``
    commits once at least ``rows`` written rows are uncommitted (the one cadence rule of every
    resumable writer, independent of the batch size).
    """

    def __init__(self, path: Path | str, shape: tuple[int, ...], dtype: str | np.dtype) -> None:
        self.path = Path(path)
        self.cursor = ResumeCursor(self.path.with_suffix(".cursor.json"))
        dtype = np.dtype(dtype)
        if self.path.exists():
            self.array = np.load(self.path, mmap_mode="r+", allow_pickle=False)
            require(
                self.array.shape == tuple(shape) and self.array.dtype == dtype,
                f"{self.path} has shape {self.array.shape}/{self.array.dtype}, "
                f"expected {shape}/{dtype}",
                repair=f"Delete {self.path} and its .cursor.json to recompute it",
            )
        else:
            require(
                self.cursor.get("rows", 0) == 0,
                f"{self.path} is missing but its cursor is not zero",
                repair=f"Delete {self.cursor.path} to recompute the array",
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.array = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=dtype, shape=tuple(shape)
            )
        self.rows_done = int(self.cursor.get("rows", 0))
        self._pending = self.rows_done

    @property
    def complete(self) -> bool:
        return self.rows_done == len(self.array)

    def write(self, start: int, block: np.ndarray) -> None:
        if start != self._pending:
            raise ValueError(
                f"Rows must be written contiguously: expected {self._pending}, got {start}"
            )
        self.array[start : start + len(block)] = block
        self._pending = start + len(block)

    def commit(self) -> None:
        if self._pending == self.rows_done:
            return
        self.array.flush()
        descriptor = os.open(self.path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
            if hasattr(os, "posix_fadvise"):  # the committed pages are clean: do not keep them
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
        release_mapping(self.array)
        self.rows_done = self._pending
        self.cursor.commit(
            rows=self.rows_done, shape=list(self.array.shape), dtype=str(self.array.dtype)
        )

    def rewind(self, rows: int) -> None:
        """Take the committed prefix back to ``rows`` (a larger cursor of another writer wins
        over this one's); the rows after it are written again."""
        require(
            0 <= rows <= self.rows_done,
            f"{self.path} has only {self.rows_done} committed rows, not {rows}",
            repair=f"Delete {self.path} and its .cursor.json to recompute it",
        )
        self.rows_done = self._pending = rows

    def commit_every(self, rows: int) -> None:
        if self._pending - self.rows_done >= rows:
            self.commit()

    def close(self) -> np.ndarray:
        """Commit and reopen read-only."""
        self.commit()
        del self.array
        return np.load(self.path, mmap_mode="r", allow_pickle=False)
