"""Run context shared by the runner and the notebooks: directories, receipts, warnings and resume.

Every stage writes into ``runs/<study>/<run>/<NN_stage>[/<captioner>][/<method>]`` (the captioner
level only for the stages that depend on it, ``StageSpec.per_captioner``). A ``receipt.json`` is
written when the stage starts (``running``) and when it ends (``complete`` or ``failed``); every
invocation is appended to ``invocations.jsonl`` and keeps its own log, so nothing of a failed
attempt is lost. A stage that was interrupted resumes in the same directory from its durable
cursors; ``--resume`` is required to continue a directory that already has a receipt.
"""

from __future__ import annotations

import os
import shlex
import socket
import time
import traceback
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from .config import Config, load_catalog, load_config, to_dict
from .profile_validation import validate
from .registry import method_spec, stage_spec
from .utils import env, memory
from .utils.event_log import (
    EventLog,
    close_invocation_log,
    io_delta,
    operation,
    process_io,
    setup_logging,
)
from .utils.integrity import WarningLog, warn_if_differs
from .utils.io import read_json, write_json


class StageNotReadyError(RuntimeError):
    """A stage needs the output of another stage that has not completed."""


def run_command(config_path: str, stage: str, method: str | None = None, *flags: str) -> str:
    """The runner command line that runs one stage (of one arm), for messages that name it."""
    parts = ["python", "-m", "caption_curation.run", "--config", config_path, "--stage", stage]
    if method is not None:
        parts += ["--method", method]
    return shlex.join([*parts, *flags])


def stage_complete(directory: Path) -> bool:
    """Whether the stage directory holds a receipt that ended ``complete``."""
    receipt = directory / "receipt.json"
    return receipt.is_file() and read_json(receipt).get("status") == "complete"


@dataclass
class RunContext:
    root: Path
    config: Config
    stage: str
    method: str | None = None
    resume: bool = False
    output: Path = field(init=False)
    events: EventLog = field(init=False)
    started_unix: float = field(init=False, default_factory=time.time)
    _receipt: dict = field(init=False, default_factory=dict, repr=False)
    _producers: set = field(init=False, default_factory=set, repr=False)
    _io_start: dict = field(init=False, default_factory=dict, repr=False)
    _watchdog: memory.MemoryWatchdog | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        spec = stage_spec(self.stage)
        if spec.scope == "arm" and self.method is None:
            raise ValueError(f"Stage {self.stage} runs once per method; pass a method")
        if self.method is not None:
            method_spec(self.method)
        self.output = self.stage_directory(self.stage, self.method if spec.scope == "arm" else None)
        self.events = EventLog(self.output / "events.jsonl")

    @property
    def watchdog(self) -> memory.MemoryWatchdog | None:
        """The memory watchdog of the started invocation (None before ``start``); engines register
        their worker process groups with it."""
        return self._watchdog

    # ---- locations -------------------------------------------------------------------------------

    @property
    def source_directory(self) -> Path:
        return self.config.run_directory(self.root)

    def stage_directory(self, stage: str, method: str | None = None) -> Path:
        """``<NN_stage>[/<captioner>][/<method>]`` of the run tree. The stages that depend on the
        captioner of the profile (``StageSpec.per_captioner``: 05 and 06) have it as a directory
        level, so that the two captioners of a source share stages 01-04 and keep their fits and
        readings apart; the directory of such a stage without a method is the captioner's."""
        spec = stage_spec(stage)
        directory = self.source_directory / spec.notebook
        if spec.per_captioner:
            directory /= self.config.training.captioner
        return directory / method if method is not None else directory

    def path(self, relative: str | Path) -> Path:
        return env.resolve(self.root, relative)

    def identity_of(self, stage: str) -> str:
        """The configuration hash a receipt of ``stage`` carries under this profile: the shared
        identity for a stage whose outputs both captioners read (stages 01-04), the whole identity
        otherwise."""
        shared = stage_spec(stage).shared
        return self.config.shared_identity if shared else self.config.identity

    @property
    def config_identity(self) -> str:
        """The configuration hash the receipt of this stage records."""
        return self.identity_of(self.stage)

    @cached_property
    def catalog(self) -> dict:
        return load_catalog(self.root)

    def require(self, stage: str, method: str | None = None) -> Path:
        """The output directory of a completed producer stage. A producer that ran under another
        configuration than this profile's is read as it is and warns once (hash policy): the
        profile of the other captioner reads the stages 01-04 of its source, whatever settings
        made them."""
        directory = self.stage_directory(stage, method)
        target = f"{stage} --method {method}" if method else stage
        if not stage_complete(directory):
            raise StageNotReadyError(
                f"Stage {target} has not completed for source {self.config.source.name}; run "
                + run_command(self.config.path, stage, method)
            )
        if (stage, method) not in self._producers:
            self._producers.add((stage, method))
            warn_if_differs(
                "producer",
                read_json(directory / "receipt.json").get("config_identity"),
                self.identity_of(stage),
                message=f"Stage {target} was produced under another configuration than "
                f"{self.config.path}; its products are read as they are",
            )
        return directory

    # ---- execution -------------------------------------------------------------------------------

    def operation(self, name: str, **fields: Any) -> AbstractContextManager[None]:
        return operation(name, self.events, device=self.config.experiment.device, **fields)

    def start(self) -> RunContext:
        """Open the invocation: checks, receipt (running), log, warnings, cgroup and watchdog.

        Notebooks call ``start()`` in their first cell and ``finish()`` in their last; scripts use
        ``with ctx.session():``. A notebook that stops midway leaves the receipt ``running``; the
        next invocation needs ``--resume`` and continues from the stage's durable state.
        """
        previous = self.previous_attempt()
        self._open_logs(previous)
        cgroup, disk = self._admit_resources()
        self._write_start_receipt(cgroup, disk)
        self._watchdog = memory.MemoryWatchdog(
            min_available_bytes=self.config.experiment.watchdog_min_available_bytes
        )
        self._watchdog.__enter__()
        return self

    def previous_attempt(self) -> dict | None:
        """The receipt of an earlier attempt; one exists only with ``--resume``."""
        receipt_path = self.output / "receipt.json"
        previous = read_json(receipt_path) if receipt_path.is_file() else None
        if previous is not None and not self.resume:
            resume = run_command(self.config.path, self.stage, self.method, "--resume")
            if previous.get("status") == "complete":
                raise FileExistsError(f"{self.output} is complete; to reuse or rerun it: {resume}")
            if previous.get("status") in ("running", "failed"):
                raise FileExistsError(
                    f"{self.output} has an unfinished attempt ({previous.get('status')}); to "
                    f"continue it from its durable state: {resume}"
                )
        return previous

    def _open_logs(self, previous: dict | None) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(self.started_unix))
        setup_logging(self.output / "logs" / f"{stamp}.log")
        WarningLog.bind(self.output / "warnings.jsonl")
        if previous is not None:
            warn_if_differs(
                "configuration",
                previous.get("config_identity"),
                self.config_identity,
                message="The configuration differs from the previous attempt of this stage",
            )

    def _admit_resources(self) -> tuple[dict, dict]:
        """Join the memory cgroup, check the disk reserve, set the caches and the temp directory;
        the resolved configuration is written next to the outputs."""
        experiment = self.config.experiment
        cgroup = memory.join_cgroup(experiment.memory_cgroup)
        disk = env.require_disk(
            self.output,
            reserve_bytes=experiment.min_disk_free_bytes,
            backing_mount=experiment.windows_backing_mount,
        )
        env.compile_cache_environment()
        os.environ.setdefault("TMPDIR", str(self.root / "data/interim/tmp"))
        Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        write_json(
            self.output / "config.json",
            {"path": self.config.path, "resolved": to_dict(self.config)},
        )
        return cgroup, disk

    def _write_start_receipt(self, cgroup: dict, disk: dict) -> None:
        self._receipt = {
            "status": "running",
            "stage": self.stage,
            "method": self.method,
            "source": self.config.source.name,
            "study_id": self.config.experiment.study_id,
            "config_identity": self.config_identity,
            "started_unix": self.started_unix,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "runtime": env.runtime_identity(),
            "device": env.device_name(self.config.experiment.device),
            "source_identity": env.source_identity(self.root),
            "cgroup": cgroup,
            "disk": disk,
        }
        write_json(self.output / "receipt.json", self._receipt)
        self.append_invocation({"event": "start", **self._receipt})
        self._io_start = process_io()

    def finish(self) -> None:
        """Close the invocation as complete."""
        self._close()
        self._receipt.update(
            status="complete",
            finished_unix=time.time(),
            wall_seconds=time.time() - self.started_unix,
            io=io_delta(self._io_start, process_io()),
            peak_pss_bytes=self._watchdog.peak_pss_bytes if self._watchdog else None,
            peak_pss_processes=self._watchdog.peak_processes if self._watchdog else None,
            peak_cgroup=self._watchdog.peak_cgroup if self._watchdog else None,
            cgroup_after=memory.cgroup_report(),
        )
        write_json(self.output / "receipt.json", self._receipt)
        self.append_invocation(
            {"event": "complete", "finished_unix": self._receipt["finished_unix"]}
        )
        WarningLog.bind(None)

    def fail(self, error: BaseException) -> None:
        """Close the invocation as failed (the durable outputs stay for ``--resume``)."""
        self._close()
        self._receipt.update(
            status="failed",
            finished_unix=time.time(),
            error=f"{type(error).__name__}: {error}",
            traceback="".join(traceback.format_exception(error, limit=20)),
            watchdog=self._watchdog.triggered if self._watchdog else None,
            cgroup_after=memory.cgroup_report(),
        )
        write_json(self.output / "receipt.json", self._receipt)
        # the receipt is overwritten by a resume; the invocation log keeps what went wrong
        self.append_invocation(
            {
                "event": "failed",
                "error": self._receipt["error"],
                "traceback": self._receipt["traceback"],
                "finished_unix": self._receipt["finished_unix"],
            }
        )
        WarningLog.bind(None)  # later warnings of this process are not this stage's

    def fail_unfinished(self, error: BaseException) -> None:
        """Mark the receipt failed if the notebook kernel left it running (it died before its own
        ``fail``); a receipt the notebook already closed stays as written."""
        receipt_path = self.output / "receipt.json"
        receipt = read_json(receipt_path) if receipt_path.is_file() else {}
        if receipt.get("status") == "running":
            self._receipt = receipt
            self.fail(error)

    def _close(self) -> None:
        if self._watchdog is not None:
            self._watchdog.__exit__(None, None, None)
        self.events.close()
        close_invocation_log()

    @contextmanager
    def session(self) -> Iterator[RunContext]:
        """``start()``/``finish()`` around a block; an exception marks the receipt failed."""
        self.start()
        try:
            yield self
        except BaseException as error:
            self.fail(error)
            raise
        self.finish()

    def append_invocation(self, record: dict) -> None:
        log = EventLog(self.output / "invocations.jsonl", max_records=1)
        log.append(record)
        log.close()


def load_project_config(config_path: str | Path, root: Path) -> Config:
    """A source profile (relative paths from the project root), validated against the registry."""
    config_path = Path(config_path)
    config = load_config(config_path if config_path.is_absolute() else root / config_path)
    validate(config)
    return config


def open_context(
    config_path: str | Path,
    stage: str,
    method: str | None = None,
    *,
    resume: bool = False,
    root: Path | None = None,
) -> RunContext:
    root = env.project_root(root)
    config = load_project_config(config_path, root)
    return RunContext(
        root=root,
        config=config,
        stage=stage,
        method=method,
        resume=resume,
    )
