"""Stopping and exclusion of a fit: signal handling and the lock of its directory."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from ..utils.integrity import require

logger = logging.getLogger(__name__)


class TrainingInterrupted(KeyboardInterrupt):
    """The fit stopped at a committed checkpoint on request."""


class StopRequest:
    """Turn SIGINT/SIGTERM into a request honoured after the current optimizer step.

    The first signal asks for a stop after the step; a second one stops at once. A child of the
    concurrent stage runs in a session of its own, so a terminal's Ctrl-C and the notebook engine's
    signals to the kernel's group do not reach it; the stage sends each child one SIGTERM.
    """

    def __init__(self) -> None:
        self.requested = False
        self._previous: dict = {}

    def _handle(self, signum, _frame) -> None:
        if self.requested:  # a second signal stops immediately
            raise KeyboardInterrupt
        logger.warning(
            "Stop requested (signal %s): finishing the current step and checkpointing", signum
        )
        self.requested = True

    def __enter__(self) -> StopRequest:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._previous[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *_: object) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)


@contextlib.contextmanager
def fit_lock(directory: Path, *, timeout_seconds: float = 300.0) -> Iterator[None]:
    """One process trains in a fit directory at a time (an advisory lock on ``.lock``, released
    when the process ends, however it ends). A fit stopped by a signal finishes its step and writes
    its checkpoint after the stage that started it has already returned, so a restart may begin
    while it is still writing: it waits here instead of reading a half-written state."""
    handle = (directory / ".lock").open("a")  # closed in `finally`
    try:
        deadline = time.monotonic() + timeout_seconds
        announced = False
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                require(
                    time.monotonic() < deadline,
                    f"{directory} is still being trained by another process",
                    repair="Wait for it to stop (it checkpoints on SIGTERM) or stop it, then rerun",
                )
                if not announced:
                    logger.info("Waiting for the process that still holds %s", directory)
                    announced = True
                time.sleep(1.0)
        yield
    finally:
        handle.close()
