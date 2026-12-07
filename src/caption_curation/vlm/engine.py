"""Parent side of the vLLM engine of the Q-Judger audit: launch the worker, exchange request files.

One ``VLMEngine`` owns one worker process (``caption_curation.vlm.worker``, ``WorkerProcess``)
started in its own process group. Requests are written as JSONL files of at most ``batch_rows``
rows into the session directory; the worker answers each with an output JSONL and a meta sidecar.
Every output must return every key exactly once (the exit code alone is never trusted: vLLM issue
#54331 can crash the hybrid NVFP4 models on sm_120 under long load). Closing the engine, an
error, a timeout or the memory watchdog tear the whole process group down (SIGTERM, wait,
SIGKILL).

A request file without an answer far past its expected time is treated as a hang: the worker is
replaced and the file sent again (``hang_retries``). The worker starts with the first request, so
a resumed stage with nothing left to do never loads the model.

Session directory: ``engine.json`` (worker options), ``ready.json`` (load time, vLLM version,
runtime flags, memory after the load), ``batches.jsonl`` (one meta record per request file and one
per hang restart) and ``worker.log``; request and output files are removed after success.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import AuditConfig, EngineConfig
from ..utils.event_log import EventLog
from ..utils.integrity import warn_if_differs
from ..utils.io import read_json, write_json, write_jsonl
from ..utils.memory import MemoryWatchdog
from .options import EngineOptions, audit_options, expected_runtime_flags, model_snapshot
from .process import (
    WORKER_MODULE,
    WorkerProcess,
    gpu_memory_used_bytes,
    read_output,
    worker_command,
    worker_environment,
)

logger = logging.getLogger(__name__)

# A real engine starts only on an (almost) idle GPU: the vLLM memory profile assumes the free
# memory is its own; a generator left resident once left it 0.4 GiB of cache.
IDLE_GPU_BYTES = 1024**3


# --------------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------------


class VLMEngine:
    """A persistent vLLM worker serving ``judge`` requests (rows checked by ``validate_rows``).

    The worker starts with the first request and loads the model once; ``close`` (also on leaving
    the ``with`` block) asks it to shut down and then kills its process group.
    """

    def __init__(
        self,
        options: EngineOptions,
        work_dir: Path | str,
        *,
        root: Path,
        runtime: EngineConfig,
        judge_contract: dict,
        watchdog: MemoryWatchdog | None = None,
        worker_module: str = WORKER_MODULE,
        max_busy_gpu_bytes: int | None = None,
    ) -> None:
        if runtime.batch_rows < 1:
            raise ValueError("batch_rows must be positive")
        timeouts = (runtime.request_timeout_seconds, runtime.load_timeout_seconds)
        if not all(0 < value < math.inf for value in timeouts):
            raise ValueError("The engine needs finite positive request and load timeouts")
        if min(runtime.stall_seconds_per_row, runtime.min_stall_seconds) <= 0:
            raise ValueError("Stall limits must be positive")
        if runtime.hang_retries < 0:
            raise ValueError("hang_retries must be nonnegative")
        self.options = options
        self.runtime = runtime
        self.work_dir = Path(work_dir)
        self.root = Path(root)
        self.python = Path(sys.executable)
        self.watchdog = watchdog
        self.judge_contract = judge_contract
        self.worker_module = worker_module
        self.max_busy_gpu_bytes = max_busy_gpu_bytes
        self.session_dir: Path | None = None
        self.ready: dict | None = None
        self.batches: list[dict] = []
        self.restarts: list[dict] = []
        self._worker: WorkerProcess | None = None
        self._meta_log: EventLog | None = None
        self._sequence = 0

    # ---- construction ----------------------------------------------------------------------------

    @classmethod
    def for_audit(
        cls,
        root: Path,
        config: AuditConfig,
        work_dir: Path | str,
        *,
        cache_directory: str = "models/huggingface",
        watchdog: MemoryWatchdog | None = None,
    ) -> VLMEngine:
        """The post-hoc judge (Q-Judger) with its registered contract."""
        from ..audit.judges import judge_contract

        contract = judge_contract(config.judge_options)
        model = model_snapshot(root, contract["model_id"], contract["revision"], cache_directory)
        return cls(
            audit_options(config, model, contract),
            work_dir,
            root=root,
            runtime=config.engine,
            watchdog=watchdog,
            judge_contract=contract,
            max_busy_gpu_bytes=IDLE_GPU_BYTES,
        )

    # ---- lifecycle -------------------------------------------------------------------------------

    def __enter__(self) -> VLMEngine:
        return self

    def __exit__(self, exc_type: type | None, *_: object) -> None:
        self.close(graceful=exc_type is None)

    @property
    def worker_pid(self) -> int | None:
        return None if self._worker is None else self._worker.pid

    def start(self) -> None:
        if self._worker is not None:
            return
        self._require_idle_gpu()
        self._open_session()
        self._spawn()
        try:
            self._await_ready()
        except BaseException:
            self.close(graceful=False)
            raise

    def _require_idle_gpu(self) -> None:
        if self.max_busy_gpu_bytes is None:
            return
        busy = gpu_memory_used_bytes()
        if busy is None:
            logger.warning(
                "GPU 0 memory could not be read (nvidia-smi); starting without the check"
            )
        elif busy > self.max_busy_gpu_bytes:
            raise RuntimeError(
                f"GPU 0 already holds {busy / 1024**3:.1f} GiB before the vLLM worker starts "
                f"(limit {self.max_busy_gpu_bytes / 1024**3:.1f} GiB); another job or a "
                "generator that was not freed is still resident (one GPU job at a time)"
            )

    def _open_session(self) -> None:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(1000):
            suffix = f"-{attempt}" if attempt else ""
            self.session_dir = self.work_dir / f"session-{stamp}-{os.getpid()}{suffix}"
            try:
                self.session_dir.mkdir()
                break
            except FileExistsError:
                continue
        write_json(self.session_dir / "engine.json", self.options.to_json())
        self._meta_log = EventLog(self.session_dir / "batches.jsonl", max_records=1)

    def _spawn(self) -> None:
        read_fd, write_fd = os.pipe()
        command = worker_command(
            self.python, self.root, self.session_dir / "engine.json", write_fd, self.worker_module
        )
        logger.info("Starting vLLM worker for %s", self.options.model_path)
        self._worker = WorkerProcess(
            command,
            env=worker_environment(self.python, self.options),
            cwd=self.session_dir,
            log_path=self.session_dir / "worker.log",
            read_fd=read_fd,
            write_fd=write_fd,
        )
        if self.watchdog is not None:
            self.watchdog.register_process_group(self._worker.pid)

    def _await_ready(self) -> None:
        ready = self._worker.receive(self.runtime.load_timeout_seconds)
        if ready.get("state") != "ready":
            raise RuntimeError(f"The vLLM worker did not become ready: {ready}")
        expected = expected_runtime_flags(self.options)
        observed = {key: ready.get("runtime_environment", {}).get(key) for key in expected}
        warn_if_differs(
            "vllm_runtime_environment",
            expected,
            observed,
            message="The vLLM worker reports other scheduling flags than were set",
        )
        write_json(self.session_dir / "ready.json", ready)
        self.ready = ready
        logger.info("vLLM worker ready after %.1f s", ready.get("load_seconds", float("nan")))

    def close(self, *, graceful: bool = True) -> None:
        """Stop the worker (see ``WorkerProcess.close``) and close the meta log."""
        if self._worker is not None:
            pid = self._worker.pid
            self._worker.close(graceful=graceful)
            if self.watchdog is not None:
                self.watchdog.unregister_process_group(pid)
        if self._meta_log is not None:
            self._meta_log.close()
        self._worker = self._meta_log = None

    # ---- request files ---------------------------------------------------------------------------

    def _run_file(self, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
        self._sequence += 1
        name = f"{self._sequence:06d}-judge"
        source = self.session_dir / f"{name}.in.jsonl"
        target = self.session_dir / f"{name}.out.jsonl"
        sidecar = Path(f"{target}.meta.json")
        write_jsonl(source, (dict(row) for row in rows), durable=False)
        self._worker.send(
            {
                "id": name,
                "kind": "judge",
                "input": str(source),
                "output": str(target),
                "options": {"contract": self.judge_contract},
            }
        )
        # A file far past its expected time is a hang (2026-10-25: the first batch of a load sat
        # for 38 minutes at 100% GPU utilization and about 110 W, without output).
        runtime = self.runtime
        stall = max(runtime.min_stall_seconds, len(rows) * runtime.stall_seconds_per_row)
        response = self._worker.receive(min(runtime.request_timeout_seconds, stall))
        if response.get("id") != name or response.get("state") != "complete":
            raise RuntimeError(f"The vLLM worker answered {response} to request {name}")
        records = read_output(target, [row["key"] for row in rows])
        meta = read_json(sidecar)
        self.batches.append(meta)
        self._meta_log.append(meta)
        for path in (source, target, sidecar):
            path.unlink()
        logger.info(
            "%s: %d rows in %.1f s (%s output tokens/s)",
            name,
            meta.get("rows", 0),
            meta.get("wall_seconds", 0.0),
            _rounded(meta.get("output_tokens_per_second")),
        )
        return records

    def _run_block(self, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
        """One request file; a stalled worker is replaced and the file sent again (at most
        ``hang_retries`` times). The stalled session directory is kept as it is."""
        for attempt in range(self.runtime.hang_retries + 1):
            try:
                return self._run_file(rows)
            except TimeoutError as error:
                if attempt == self.runtime.hang_retries:
                    raise
                restart = {
                    "event": "hang_restart",
                    "kind": "judge",
                    "rows": len(rows),
                    "stalled_session": str(self.session_dir),
                    "error": str(error),
                }
                logger.warning("%s; restarting the worker and sending the batch again", error)
                self.close(graceful=False)
                self._wait_for_idle_gpu()
                self.start()
                self.restarts.append(restart)
                self._meta_log.append(restart)
        raise AssertionError("unreachable")

    def _wait_for_idle_gpu(self, seconds: float = 120.0, interval: float = 2.0) -> None:
        """Give the driver time to release a killed worker's memory before the next start."""
        if self.max_busy_gpu_bytes is None:
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            busy = gpu_memory_used_bytes()
            if busy is None or busy <= self.max_busy_gpu_bytes:
                return
            time.sleep(interval)

    # ---- requests --------------------------------------------------------------------------------

    def judge(self, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
        validate_rows(rows)
        if not rows:
            return []
        self.start()
        results: list[dict] = []
        try:
            for begin in range(0, len(rows), self.runtime.batch_rows):
                block = rows[begin : begin + self.runtime.batch_rows]
                results.extend(self._run_block(block))
        except BaseException:
            self.close(graceful=False)
            raise
        return results


def _rounded(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


# --------------------------------------------------------------------------------------------------
# Request rows of the worker protocol
# --------------------------------------------------------------------------------------------------


REQUIRED_FIELDS = ("key", "caption", "image_path")


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Every row has the fields of a judge request and the keys are unique."""
    required = REQUIRED_FIELDS
    keys = set()
    for row in rows:
        missing = [name for name in required if name not in row]
        if missing:
            raise ValueError(f"A judge request row lacks {missing}: {dict(row)}")
        keys.add(row["key"])
    if len(keys) != len(rows):
        raise ValueError("Judge request keys must be unique")
