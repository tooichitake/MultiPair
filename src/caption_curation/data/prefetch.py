"""Host-to-device transfer of the training path.

``to_device`` is the one device move of a batch (features FP32, tokens long);
``CUDADevicePrefetcher`` overlaps it with the step. It delivers byte-identical batches to a plain
loader; it only hides latency.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _batch_dtype(key: str | None, value: torch.Tensor) -> torch.dtype:
    if key in ("input_ids", "target_ids"):
        return torch.long
    return torch.float32 if value.is_floating_point() else value.dtype


def map_tensors(
    value: Any, function: Callable[[str | None, torch.Tensor], Any], key: str | None = None
) -> Any:
    """Apply ``function(key, tensor)`` to every tensor of a nested dict/list/tuple.

    ``key`` is the name of the nearest enclosing mapping entry; containers keep their type (a
    ``state_dict`` stays an ``OrderedDict``), other leaves are returned unchanged.
    """
    if torch.is_tensor(value):
        return function(key, value)
    if isinstance(value, dict):
        return type(value)(
            (name, map_tensors(item, function, name)) for name, item in value.items()
        )
    if isinstance(value, Mapping):
        return {name: map_tensors(item, function, name) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map_tensors(item, function, key) for item in value)
    return value


def to_device(batch: Any, device: torch.device | str) -> Any:
    """Features become FP32, tokens long; other integer metadata keeps its dtype."""
    return map_tensors(
        batch,
        lambda key, value: value.to(device, dtype=_batch_dtype(key, value), non_blocking=True),
    )


class CUDADevicePrefetcher:
    """FIFO upload with one future batch on an independent CUDA copy stream.

    Host batches must be pinned CPU tensors. Host references stay owned until their copy event
    completes; device tensors are recorded on the consumer stream before they are yielded. Fetching
    ahead never advances a consumed-sample cursor (only completed optimizer steps do).
    """

    def __init__(
        self,
        batches: Iterable,
        *,
        device: torch.device | str,
        max_prefetch_bytes: int,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CUDADevicePrefetcher needs a CUDA device; use to_device otherwise")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._source = iter(batches)
        self.max_prefetch_bytes = int(max_prefetch_bytes)
        if self.max_prefetch_bytes <= 0:
            raise ValueError("The device-prefetch budget must be positive")
        self._stream = torch.cuda.Stream(device=self.device)
        self._pending = None
        self._hosts: deque = deque()
        self._last_yield_bytes = 0
        self._closed = False
        self._exhausted = False
        # Diagnostics only, logged once on close.
        self._yielded = self._host_waits = self._max_live_bytes = 0
        self._source_wait_seconds = 0.0

    def __iter__(self) -> CUDADevicePrefetcher:
        return self

    def _read(self):
        started = time.perf_counter()
        try:
            batch = next(self._source)
        except StopIteration:
            self._exhausted = True
            return None, False
        finally:
            self._source_wait_seconds += time.perf_counter() - started
        return batch, True

    def _release_hosts(self) -> None:
        while self._hosts and self._hosts[0][0].query():
            self._hosts.popleft()
        if len(self._hosts) >= 2:
            retired = self._hosts.popleft()
            retired[0].synchronize()
            self._host_waits += 1

    def _preload(self) -> None:
        if self._exhausted:
            return
        self._release_hosts()
        host_batch, available = self._read()
        if not available:
            return
        size = 0

        def inspect(key: str | None, value: torch.Tensor) -> torch.Tensor:
            nonlocal size
            if value.device.type != "cpu":
                raise ValueError("Device prefetch expects CPU loader tensors before upload")
            if not value.is_pinned():
                raise ValueError("CUDA prefetch requires pinned-memory batches")
            dtype = _batch_dtype(key, value)
            # A combined device/dtype conversion may stage the source dtype on CUDA first.
            per_element = dtype.itemsize + (value.element_size() if dtype != value.dtype else 0)
            size += value.numel() * per_element
            return value

        map_tensors(host_batch, inspect)
        live_bytes = self._last_yield_bytes + size
        if live_bytes > self.max_prefetch_bytes:
            raise MemoryError("Current and prefetched batches exceed the device-prefetch budget")
        with torch.cuda.stream(self._stream):
            device_batch = to_device(host_batch, self.device)
            ready = torch.cuda.Event()
            ready.record(self._stream)
        self._hosts.append((ready, host_batch))
        self._pending = (device_batch, ready, size)
        self._max_live_bytes = max(self._max_live_bytes, live_bytes)

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        try:
            if self._pending is None:
                self._preload()
            if self._pending is None:
                self.close()
                raise StopIteration
            result, ready, size = self._pending
            self._pending = None
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(ready)
            map_tensors(result, lambda _, value: value.record_stream(consumer) or value)
            self._last_yield_bytes = size
            self._preload()
            self._yielded += 1
            return result
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup:
                error.add_note(f"Prefetch cleanup also failed: {cleanup!r}")
            raise

    def close(self) -> None:
        """Finish owned copies and release host references (the batch source closes itself)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.synchronize()
        finally:
            self._pending = None
            self._hosts.clear()
            close = getattr(self._source, "close", None)
            if close is not None:
                close()
            logger.debug(
                "Device prefetch: %d batches, %d host waits, %.1f s source wait, "
                "at most %d live bytes",
                self._yielded,
                self._host_waits,
                self._source_wait_seconds,
                self._max_live_bytes,
            )
