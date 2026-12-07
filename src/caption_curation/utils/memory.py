"""Memory-safe reading of large arrays, page-cache release, cgroup membership and a watchdog.

The project relies on a memory cgroup (configured per machine) for the hard limit; the code itself
streams big arrays in bounded chunks and releases page cache behind sequential reads so the guest
cache cannot push a 32 GB Windows host into paging.
"""

from __future__ import annotations

import _thread
import contextlib
import logging
import mmap
import os
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike

from .integrity import require

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

CGROUP_ROOT = Path("/sys/fs/cgroup")


# --------------------------------------------------------------------------------------------------
# Page cache
# --------------------------------------------------------------------------------------------------


def release_mapping(array: np.ndarray) -> bool:
    """Drop the page-table residency of a read-only memory map; bytes on disk stay valid."""
    base = array
    while getattr(base, "base", None) is not None and not isinstance(base, mmap.mmap):
        base = base.base
    handle = base if isinstance(base, mmap.mmap) else getattr(array, "_mmap", None)
    if handle is None:
        return False
    try:
        handle.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        return False
    return True


def open_image_uncached(path: Path | str) -> Image.Image:
    """A PIL image decoded from the file's bytes, with the file's pages dropped from the page cache
    (a pass over 540k JPEGs would otherwise fill it with 56 GB the decoder never reads again)."""
    import io

    from PIL import Image

    descriptor = os.open(path, os.O_RDONLY)
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read()
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)
    return Image.open(io.BytesIO(data))


def process_tree_pss() -> int:
    """Proportional set size of this process and its children (RSS double-counts shared pages)."""
    import psutil

    process = psutil.Process()
    total = 0
    for member in (process, *process.children(recursive=True)):
        try:
            info = member.memory_full_info()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        total += getattr(info, "pss", info.rss)
    return total


def process_tree_pss_by_process(limit: int = 6) -> list[dict[str, Any]]:
    """The ``limit`` largest members of this process's tree by PSS: ``pid``, ``name`` (command
    line cut to 80 characters) and ``pss_bytes``. Recorded at the peak of a stage, so that a
    receipt says which process (an engine core, a fit child, a worker) held the memory."""
    import psutil

    process = psutil.Process()
    rows: list[dict[str, Any]] = []
    for member in (process, *process.children(recursive=True)):
        try:
            info = member.memory_full_info()
            name = " ".join(member.cmdline())[:80] or member.name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        rows.append(
            {"pid": member.pid, "name": name, "pss_bytes": int(getattr(info, "pss", info.rss))}
        )
    return sorted(rows, key=lambda row: -row["pss_bytes"])[:limit]


def cgroup_memory_split() -> dict[str, int]:
    """The cgroup's ``memory.current`` and the parts of ``memory.stat`` that decide whether it can
    still give memory back: ``anon``, ``shmem`` and ``kernel`` cannot be reclaimed, ``file`` (page
    cache, which counts toward ``memory.high`` and ``memory.max``) can. Empty without a cgroup."""
    path = current_cgroup()
    if not path:
        return {}
    directory = CGROUP_ROOT / path.lstrip("/")
    try:
        current = int((directory / "memory.current").read_text())
        stat = dict(
            line.split() for line in (directory / "memory.stat").read_text().splitlines() if line
        )
    except (OSError, ValueError):
        return {}
    split = {"current": current}
    for name in ("anon", "file", "shmem", "kernel"):
        if name in stat:
            split[name] = int(stat[name])
    return split


def host_available_bytes() -> int:
    import psutil

    return int(psutil.virtual_memory().available)


def current_cgroup() -> str | None:
    """The cgroup v2 path of this process, e.g. ``/ccjob``."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    return next((line.split("::", 1)[1] for line in lines if line.startswith("0::")), None)


def cgroup_report(path: str | None = None) -> dict[str, Any]:
    """memory.high / memory.max / memory.events / memory.pressure of a cgroup (default: our own)."""
    path = current_cgroup() if path is None else path
    report: dict[str, Any] = {"path": path}
    if not path:
        return report
    directory = CGROUP_ROOT / path.lstrip("/")
    for name in ("memory.high", "memory.max", "memory.current", "memory.events", "memory.pressure"):
        file = directory / name
        if file.is_file():
            text = file.read_text().strip()
            report[name] = (
                dict(line.split(maxsplit=1) for line in text.splitlines())
                if name == "memory.events"
                else text
            )
    return report


def join_cgroup(path: str) -> dict[str, Any]:
    """Move this process into ``path`` (an empty string does nothing) and report its limits."""
    if not path:
        return {"path": current_cgroup(), "joined": False}
    if current_cgroup() != path:
        procs = CGROUP_ROOT / path.lstrip("/") / "cgroup.procs"
        try:
            procs.write_text(str(os.getpid()))
        except OSError as error:
            raise RuntimeError(
                f"Cannot join the memory cgroup {path} ({error}). Start the job inside it, e.g. "
                f"sh -c 'echo $$ > {procs}; exec CMD', or set experiment.memory_cgroup = \"\"."
            ) from error
    return {**cgroup_report(path), "joined": True}


class MemoryWatchdog:
    """Interrupt the main thread (and stop registered child process groups) on low host memory.

    Checks every ``interval`` seconds; below ``min_available_bytes`` it terminates registered child
    groups (vLLM, generation workers) and raises ``KeyboardInterrupt`` in the main thread, so the
    job stops at its last committed state instead of freezing the machine. Every
    ``pss_every`` checks it also samples the process tree's PSS (``peak_pss_bytes``, recorded in the
    stage receipt together with the largest processes and the cgroup's anonymous / page-cache
    split at that sample).
    """

    def __init__(
        self,
        *,
        min_available_bytes: int = int(2.5 * 1024**3),
        interval: float = 2.0,
        pss_every: int = 5,
    ) -> None:
        self.min_available_bytes, self.interval, self.pss_every = (
            min_available_bytes,
            interval,
            pss_every,
        )
        self.peak_pss_bytes = 0
        # who held the memory at the highest sample, and what the cgroup looked like then
        self.peak_processes: list[dict[str, Any]] = []
        self.peak_cgroup: dict[str, int] = {}
        self._children: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.triggered: dict[str, Any] | None = None

    def register_process_group(self, pgid: int) -> None:
        self._children.add(pgid)

    def unregister_process_group(self, pgid: int) -> None:
        self._children.discard(pgid)

    def _sample_peak(self) -> None:
        total = process_tree_pss() or 0
        if total > self.peak_pss_bytes:
            self.peak_pss_bytes = total
            self.peak_processes = process_tree_pss_by_process()
            self.peak_cgroup = cgroup_memory_split()

    def _run(self) -> None:
        checks = 0
        while not self._stop.wait(self.interval):
            checks += 1
            if checks % self.pss_every == 1:
                self._sample_peak()
            available = host_available_bytes()
            if available >= self.min_available_bytes:
                continue
            self.triggered = {
                "time_unix": time.time(),
                "reason": "host_available",
                "host_available_bytes": available,
                "cgroup": cgroup_report(),
                "processes": process_tree_pss_by_process(),
            }
            logger.error(
                "Memory watchdog: host available %.2f GiB below %.2f GiB; stopping",
                available / 1024**3,
                self.min_available_bytes / 1024**3,
            )
            for pgid in list(self._children):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGTERM)
            _thread.interrupt_main()
            return

    def __enter__(self) -> MemoryWatchdog:
        self._thread = threading.Thread(target=self._run, name="memory-watchdog", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        # one reading at the end: a stage shorter than the first check (a 2 s review) would
        # otherwise record a peak of 0
        self._sample_peak()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 2)


# --------------------------------------------------------------------------------------------------
# Block-wise reading of large arrays
# --------------------------------------------------------------------------------------------------


def release_input(array: np.ndarray) -> None:
    """Drop the pages a sequential read of a memory-mapped array left behind (no-op otherwise)."""
    if not isinstance(array, np.memmap):
        return
    release_mapping(array)
    name = getattr(array, "filename", None)
    if name is not None and hasattr(os, "posix_fadvise"):
        descriptor = os.open(name, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)


def iter_blocks(
    array: np.ndarray, chunk_rows: int, dtype: DTypeLike | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """``(start, block)`` for consecutive row blocks of ``array`` as fresh arrays.

    ``dtype=None`` keeps the stored dtype. The input is released after every block.
    """
    for start in range(0, len(array), chunk_rows):
        yield start, np.array(array[start : start + chunk_rows], dtype=dtype)
        release_input(array)


def gather_rows(
    array: np.ndarray, rows: np.ndarray, chunk_rows: int, dtype: DTypeLike | None = None
) -> np.ndarray:
    """``array[rows]`` for ascending ``rows``, read block by block (no whole-file residency).

    ``rows`` must be one-dimensional integers inside the array and in non-decreasing order: the
    blocks are read once, so an unsorted or out-of-range row would otherwise leave its output
    row uninitialised."""
    rows = np.asarray(rows)
    require(
        rows.ndim == 1 and (rows.dtype.kind in "iu" or len(rows) == 0),
        "gather_rows needs a one-dimensional array of integer row indices",
        repair="Pass np.sort(rows) as int64",
    )
    rows = rows.astype(np.int64)
    require(
        len(rows) == 0
        or (rows[0] >= 0 and rows[-1] < len(array) and bool((np.diff(rows) >= 0).all())),
        f"gather_rows rows must lie in [0, {len(array)}) and ascend",
        repair="Sort the rows and check them against the array's length",
    )
    out = None
    for start, block in iter_blocks(array, chunk_rows, dtype):
        low, high = np.searchsorted(rows, [start, start + len(block)])
        if out is None:
            out = np.empty((len(rows), *block.shape[1:]), dtype=block.dtype)
        out[low:high] = block[rows[low:high] - start]
    if out is None:  # an empty array
        out = np.empty((0, *np.shape(array)[1:]), dtype=dtype or np.asarray(array).dtype)
    return out
