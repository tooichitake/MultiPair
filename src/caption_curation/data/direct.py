"""Thread-based batch reader of the training pairs: rows go straight into pinned memory.

``DirectLoader`` reads the large rows (the 73.5 KiB patch rows) with positional reads of a thread
pool directly into the pinned batch tensors and gathers the small rows from the memory maps, so a
fit needs neither worker processes nor extra copies and many rows are in flight at once (a
DataLoader with worker processes delivered about 40 batches per second in total on this host, so
one fit was starved and several fits shared the same ceiling).

The batches are the ones a ``DataLoader`` with the same order would deliver: the same dtypes
(feature maps float16, token arrays as stored, loss weights float64) and the same values, pinned,
so ``CUDADevicePrefetcher`` takes them unchanged. Rows read are dropped from the page cache at once
(``posix_fadvise(DONTNEED)``): the working set of a window is larger than the memory of the host.
"""

from __future__ import annotations

import contextlib
import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from ..utils.integrity import require
from .datasets import BANK_COLUMNS, PAIR_FIELDS, PairFeatureDataset

# Rows of at least this many bytes are read with a positional read; smaller ones (global feature,
# token ids) are gathered from the memory maps, whose pages stay hot.
LARGE_ROW_BYTES = 64 * 1024
DROP_CACHE_EVERY_BATCHES = 64  # about 600 MB of patch rows between two cache drops
CHUNK_ROWS = 16  # rows per pool task: a batch is read by batch_size / CHUNK_ROWS tasks at once


@dataclass(frozen=True)
class _Field:
    """How one field of a pair is read: its bank per pair, the row layout, the bank files."""

    name: str
    column: int
    row_bytes: int
    shape: tuple[int, ...]
    dtype: np.dtype
    large: bool


def _row_layout(descriptor: dict) -> tuple[tuple[int, ...], np.dtype, int]:
    shape, dtype = tuple(descriptor["shape"][1:]), np.dtype(descriptor["dtype"])
    strides = tuple(descriptor["strides"])
    contiguous = tuple(
        int(np.prod(shape[axis + 1 :], dtype=np.int64)) * dtype.itemsize
        for axis in range(len(shape))
    )
    require(
        strides[1:] == contiguous,
        "A direct-read bank needs C-contiguous rows",
        repair="Store the bank with C-contiguous rows",
    )
    return shape, dtype, int(strides[0])


class DirectBatches(Iterator):
    """The batches of one window: ``prefetch_batches`` are being read while one is consumed."""

    def __init__(self, loader: DirectLoader, indices: np.ndarray) -> None:
        self.loader = loader
        self.indices = indices
        self.count = len(indices) // loader.batch_size  # drop_last
        self.next_batch = 0
        self.pending: deque[tuple[dict, list[Future]]] = deque()
        self.served = 0
        self._schedule()

    def __len__(self) -> int:
        return self.count - (self.next_batch - len(self.pending))

    def _schedule(self) -> None:
        loader = self.loader
        while len(self.pending) < loader.prefetch_batches and self.next_batch < self.count:
            start = self.next_batch * loader.batch_size
            self.pending.append(loader.submit(self.indices[start : start + loader.batch_size]))
            self.next_batch += 1

    def __iter__(self) -> DirectBatches:
        return self

    def __next__(self) -> dict:
        if not self.pending:
            raise StopIteration
        batch, futures = self.pending.popleft()
        try:
            for future in futures:
                future.result()
        except BaseException:
            self.close()
            raise
        self._schedule()
        self.served += 1
        if self.served % DROP_CACHE_EVERY_BATCHES == 0:
            self.loader.drop_cache()
        return batch

    def close(self) -> None:
        """Cancel the reads not started and wait for the running ones: a pinned buffer must not
        be recycled while a pool thread still writes into it."""
        pending, self.pending = self.pending, deque()
        for _, futures in pending:
            for future in futures:
                future.cancel()
        for _, futures in pending:
            for future in futures:
                with contextlib.suppress(BaseException):
                    future.result()


class DirectLoader:
    """The loader of one training job that reads straight into pinned memory (see the module).

    ``window`` takes a persisted permutation and a start batch and returns the iterator of the
    batches that remain; ``close`` (or leaving the ``with`` block) stops the threads and closes
    the bank files.
    """

    def __init__(
        self,
        dataset: PairFeatureDataset,
        *,
        batch_size: int,
        threads: int,
        prefetch_batches: int,
    ) -> None:
        require(
            batch_size >= 1 and threads >= 1 and prefetch_batches >= 1,
            "The direct loader needs a positive batch size, thread count and prefetch depth",
            repair="Check the captioner's batch_size ([pcmnet] or [viecap]) and the loader",
        )
        self.dataset, self.batch_size = dataset, int(batch_size)
        self.prefetch_batches = int(prefetch_batches)
        self.pinned = torch.cuda.is_available()  # pinning needs CUDA (PyTorch warns on CPU)
        self.fields: list[_Field] = []
        for name, column in zip(PAIR_FIELDS, BANK_COLUMNS, strict=True):
            banks = np.unique(dataset.coordinates[:, column])
            layouts = {_row_layout(dataset.descriptors[int(bank)]) for bank in banks}
            require(
                len(layouts) == 1,
                f"The banks of field {name} disagree on the row layout",
                repair="Rerun stage 04 for this method: the rows of its feature view must have the "
                "shape and dtype of the pool's",
            )
            shape, dtype, _ = next(iter(layouts))
            row_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            self.fields.append(
                _Field(name, column, row_bytes, shape, dtype, row_bytes >= LARGE_ROW_BYTES)
            )
        # Small banks are mapped here (their pages stay hot); large ones are read through a file
        # descriptor and never mapped by this process.
        self._descriptors = dataset.descriptors
        self._fds: dict[int, int] = {}
        self._arrays: dict[int, np.ndarray] = {}
        for field in self.fields:
            for bank in np.unique(dataset.coordinates[:, field.column]):
                bank = int(bank)
                if field.large:
                    path = self._descriptors[bank]["path"]
                    self._fds[bank] = os.open(path, os.O_RDONLY)
                else:
                    self._arrays[bank] = dataset.banks.get(bank)
        self._offsets = np.array([int(d["offset"]) for d in self._descriptors], dtype=np.int64)
        self._strides = np.array([int(d["strides"][0]) for d in self._descriptors], dtype=np.int64)
        self._pool = ThreadPoolExecutor(max_workers=int(threads), thread_name_prefix="row-reader")
        self._windows: list[DirectBatches] = []

    # ---- reading --------------------------------------------------------------------------------

    def submit(self, indices: np.ndarray) -> tuple[dict, list[Future]]:
        """Allocate the pinned batch of the pairs ``indices`` and start reading it."""
        count = len(indices)
        coordinates = self.dataset.coordinates[indices]
        batch = {
            field.name: torch.empty(
                (count, *field.shape), dtype=_torch_dtype(field.dtype), pin_memory=self.pinned
            )
            for field in self.fields
        }
        batch["loss_weights"] = torch.empty(count, dtype=torch.float64, pin_memory=self.pinned)
        batch["loss_weights"].numpy()[:] = self.dataset.scores[indices]
        futures = [
            self._pool.submit(
                self._read_rows, batch, coordinates, start, min(start + CHUNK_ROWS, count)
            )
            for start in range(0, count, CHUNK_ROWS)
        ]
        return batch, futures

    def _read_rows(self, batch: dict, coordinates: np.ndarray, start: int, stop: int) -> None:
        """Fill rows ``start:stop`` of every field. The Python work per row is kept to one
        positional read: the pool threads share the interpreter lock with the training step."""
        for field in self.fields:
            target = batch[field.name].numpy()
            banks = coordinates[start:stop, field.column]
            rows = coordinates[start:stop, field.column + 1]
            if field.large:
                size = field.row_bytes
                view = memoryview(target[start:stop].reshape(-1).view(np.uint8))
                strides = self._strides[banks]
                offsets = (self._offsets[banks] + rows * strides).tolist()
                for position, (bank, offset) in enumerate(
                    zip(banks.tolist(), offsets, strict=True)
                ):
                    destination = view[position * size : (position + 1) * size]
                    if os.preadv(self._fds[bank], [destination], offset) != size:
                        raise OSError(f"Short read of a {field.name} row")
            else:
                for bank in np.unique(banks).tolist():
                    selected = banks == bank
                    target[start:stop][selected] = self._arrays[bank][rows[selected]]

    def drop_cache(self) -> None:
        """Forget the cached pages of the large banks (the rows are consumed once per window and
        the working set exceeds the memory of the host)."""
        for fd in self._fds.values():
            with contextlib.suppress(AttributeError, OSError):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    # ---- the loader interface -------------------------------------------------------------------

    def window(self, permutation: np.ndarray, *, start_batch: int = 0) -> DirectBatches:
        permutation = np.asarray(permutation, dtype=np.int64)
        start = int(start_batch) * self.batch_size
        require(
            0 <= start <= len(permutation),
            "Consumed sampler offset is outside the permutation",
            repair="Check the persisted permutation and the checkpoint's step",
        )
        for previous in self._windows:
            previous.close()
        batches = DirectBatches(self, permutation[start:])
        self._windows = [batches]
        return batches

    def close(self) -> None:
        for window in self._windows:
            window.close()
        self._windows = []
        self._pool.shutdown(wait=True, cancel_futures=True)
        for fd in self._fds.values():
            with contextlib.suppress(OSError):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()

    def __enter__(self) -> DirectLoader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _torch_dtype(dtype: np.dtype) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype
