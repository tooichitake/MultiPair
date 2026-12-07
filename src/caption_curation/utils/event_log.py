"""Logging setup, JSONL event logs and timed operations with resource readings."""

from __future__ import annotations

import logging
import os
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .io import json_dumps

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _InvocationLog(logging.FileHandler):
    """The log file of one stage invocation (marks the handlers ``setup_logging`` owns)."""


def _is_console(handler: logging.Handler) -> bool:
    return isinstance(handler, logging.StreamHandler) and not isinstance(
        handler, logging.FileHandler
    )


def setup_logging(log_file: Path | str | None = None, *, level: int = logging.INFO) -> None:
    """Console plus an optional file handler on the root logger.

    Idempotent: a console handler that already exists (also one from ``logging.basicConfig``) is
    kept, and the log file of an earlier invocation in the same process stops receiving lines, so
    every invocation's log holds its own lines only.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not any(_is_console(handler) for handler in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter(FORMAT, "%H:%M:%S"))
        root.addHandler(console)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        target = str(log_file.resolve())
        for handler in list(root.handlers):
            if isinstance(handler, _InvocationLog) and handler.baseFilename != target:
                root.removeHandler(handler)
                handler.close()
        if not any(getattr(handler, "baseFilename", None) == target for handler in root.handlers):
            handler = _InvocationLog(log_file, encoding="utf-8")
            handler.setFormatter(logging.Formatter(FORMAT))
            root.addHandler(handler)


def close_invocation_log() -> None:
    """Detach and close the log file of the invocation that has ended, so that the lines the process
    logs afterwards (the runner's own, the next stage's first ones) do not extend a finished
    stage's log when stages run one after another in one process (``--engine python``)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, _InvocationLog):
            root.removeHandler(handler)
            handler.close()


class EventLog:
    """Buffered JSONL events, fsynced every ``max_records`` records or ``max_seconds`` seconds.

    The directory is created with the first write, so opening a log (building a run context to
    inspect or plan a stage) leaves the disk untouched.
    """

    def __init__(
        self, path: Path | str, *, max_records: int = 64, max_seconds: float = 5.0
    ) -> None:
        self.path = Path(path)
        self.max_records, self.max_seconds = max_records, max_seconds
        self._pending: list[str] = []
        self._last_flush = time.monotonic()

    def append(self, record: dict[str, Any]) -> None:
        self._pending.append(json_dumps(record, indent=None) + "\n")
        if (
            len(self._pending) >= self.max_records
            or time.monotonic() - self._last_flush >= self.max_seconds
        ):
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One append of the whole batch of lines: processes that log to the same file at the same
        # time (fits training side by side) never interleave inside a line.
        payload = memoryview("".join(self._pending).encode("utf-8"))
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            while payload:
                payload = payload[os.write(descriptor, payload) :]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._pending.clear()
        self._last_flush = time.monotonic()

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


IO_FIELDS = ("rchar", "wchar", "read_bytes", "write_bytes")
SECTOR_BYTES = 512  # /proc/diskstats counts 512-byte sectors


def process_io() -> dict[str, int]:
    """I/O counters for a before/after delta.

    ``/proc/self/io`` (bytes this process requested and that reached storage) where the kernel
    keeps task I/O accounting; otherwise (the WSL kernel) the system-wide bytes read and written
    on whole disks from ``/proc/diskstats``, marked ``disk_scope = 1`` (one GPU job runs at a time,
    the seeds of one arm may train as concurrent child processes, so the delta is the job's disk
    traffic plus that of its sibling fits and background noise).
    """
    try:
        lines = Path("/proc/self/io").read_text().splitlines()
        values = dict(line.split(": ", 1) for line in lines if ": " in line)
        return {name: int(values[name]) for name in IO_FIELDS if name in values}
    except OSError:
        pass
    try:
        rows = [line.split() for line in Path("/proc/diskstats").read_text().splitlines()]
    except OSError:
        return {}
    try:  # whole disks only (no partitions, RAM disks or loop devices)
        whole = {
            path.name
            for path in Path("/sys/block").iterdir()
            if not path.name.startswith(("ram", "loop"))
        }
    except OSError:
        whole = set()
    disks = [row for row in rows if len(row) > 9 and row[2] in whole]
    return {
        "read_bytes": sum(int(row[5]) for row in disks) * SECTOR_BYTES,
        "write_bytes": sum(int(row[9]) for row in disks) * SECTOR_BYTES,
        "disk_scope": 1,
    }


def io_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    delta = {name: after[name] - before[name] for name in after if name in before}
    if "disk_scope" in delta:
        delta["disk_scope"] = after["disk_scope"]
    return delta


def resource_reading(device: str | None = "cuda") -> dict[str, Any]:
    """Host available memory, process-tree PSS and (if CUDA is in use) GPU memory."""
    from .memory import host_available_bytes, process_tree_pss

    reading: dict[str, Any] = {
        "host_available_bytes": host_available_bytes(),
        "process_tree_pss_bytes": process_tree_pss(),
    }
    if device and str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            reading.update(
                cuda_free_bytes=free,
                cuda_total_bytes=total,
                cuda_max_allocated_bytes=torch.cuda.max_memory_allocated(),
                cuda_max_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
    return reading


@contextmanager
def operation(
    name: str, events: EventLog | None = None, *, device: str | None = "cuda", **fields: Any
) -> Iterator[None]:
    """Time a named block and record wall seconds, peak CUDA memory, PSS before and after, and
    the bytes this process read and wrote meanwhile."""
    log = logging.getLogger("caption_curation.operation")
    started_unix, started = time.time(), time.perf_counter()
    before = resource_reading(device)
    io_before = process_io()
    if device and str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
    log.info("start %s", name)
    status = "failed"
    try:
        yield
        status = "complete"
    finally:
        record = {
            "event": "operation",
            "name": name,
            "status": status,
            "started_unix": started_unix,
            "wall_seconds": time.perf_counter() - started,
            "before": before,
            "after": resource_reading(device),
            "io": io_delta(io_before, process_io()),
            **fields,
        }
        log.info("%s %s in %.1f s", status, name, record["wall_seconds"])
        if events is not None:
            events.append(record)
            events.flush()


# --------------------------------------------------------------------------------------------------
# Known third-party console noise
# --------------------------------------------------------------------------------------------------


# (category, message regex) of warnings that only repeat library-internal facts
KNOWN_WARNINGS = (
    (FutureWarning, r"`torch_dtype` is deprecated"),  # diffusers' own from_pretrained plumbing
    (UserWarning, r"Dynamo detected a call to a `functools.lru_cache`"),  # torch.compile
    (Warning, r"IProgress not found"),  # tqdm.auto without ipywidgets (TqdmWarning)
)
PROGRESS_LIBRARIES = ("diffusers", "transformers", "huggingface_hub")
THIRD_PARTY_LOGGERS = ("open_clip", "httpx", "httpcore", "urllib3", "filelock", "PIL", "timm")


class _DropEmptyFloat32Notice(logging.Filter):
    """diffusers' "modules that should be kept in float32: []" (an empty list: nothing to keep)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "should be kept in float32: []" not in record.getMessage()


class _DropRootInfo(logging.Filter):
    """open_clip reports its model loading with ``logging.info`` on the root logger."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "root" and record.levelno < logging.WARNING)


def quiet_third_party(*, import_libraries: bool = False) -> None:
    """Disable progress bars and filter the known warnings of the heavy libraries.

    ``import_libraries`` imports diffusers, transformers and huggingface_hub to switch their
    progress bars off programmatically (the FLUX child imports them anyway); without it only
    libraries that are already imported are touched and the environment variable covers the rest.
    """
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for category, message in KNOWN_WARNINGS:
        warnings.filterwarnings("ignore", message=message, category=category)
    for name in THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    root = logging.getLogger()
    if not any(isinstance(entry, _DropRootInfo) for entry in root.filters):
        root.addFilter(_DropRootInfo())
    for library in PROGRESS_LIBRARIES:
        if library not in sys.modules and not import_libraries:
            continue
        try:
            if library == "huggingface_hub":
                from huggingface_hub.utils import disable_progress_bars

                disable_progress_bars()
            elif library == "diffusers":
                from diffusers.utils import logging as library_logging

                library_logging.disable_progress_bar()
                # the library's own stream handler (it logs from child loggers, so a filter on
                # the "diffusers" logger would not see those records)
                for handler in library_logging.get_logger("diffusers").handlers:
                    if not any(
                        isinstance(entry, _DropEmptyFloat32Notice) for entry in handler.filters
                    ):
                        handler.addFilter(_DropEmptyFloat32Notice())
            else:
                from transformers.utils import logging as library_logging

                library_logging.disable_progress_bar()
        except ImportError:
            continue
