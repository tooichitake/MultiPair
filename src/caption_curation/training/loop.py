"""Train one fit of any captioner: a fixed optimizer-step budget, every benchmark per window.

The fit is whatever its ``FitKit`` makes (``training.kit``): the loop builds the kit's trainer,
draws the kit's batches in the persisted data order and decodes the kit's benchmarks after every
window; it knows no captioner and no run directory. Nothing a window scores reaches the training:
the decode restores the random state, and the only thing the scores decide is which window's
weights are kept.

Layout of a fit directory::

    checkpoints/step-XXXXXXX.pt(.json)   the latest full state (the resume point); a completed
                                         fit has none
    checkpoints/window-NN.weights.pt(.json)   the weights of the best window on the source's own
                                         benchmark and of the last window
    latest.json                          pointer to the resume state, while the fit runs
    best.json / last.json                pointers to those weights (``training.checkpoints``)
    budget.json                          the step budget the fit was started with
    permutation_window_XX.npy(.json)     the persisted data order
    windows/window_XX/                   <benchmark>/predictions.jsonl and scores.npz for every
                                         benchmark, summary.json (``training.windows``)
    step_events.jsonl                    loss, learning rate, gradient norm, timings of every step
    resource_events.jsonl                memory and GPU readings at every checkpoint
    window_scores.csv, training_curves.png   the reporting copies written by the training stage
    .lock                                the advisory lock of the fit directory
    job.json                             the completed fit (with the protocol record it was
                                         trained under)

A full checkpoint is committed at the end of every window and when a stop is requested, nowhere
else: a crash costs at most the window in progress. Interrupting (Ctrl-C / SIGTERM) finishes the
current optimizer step, writes a checkpoint and stops; the next run resumes from ``latest.json``
with identical data order, RNG and optimizer state. However a fit ends, its batch source and
event logs are closed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from ..utils.event_log import EventLog, resource_reading
from ..utils.integrity import warn_if_differs
from ..utils.io import atomic_write, read_json, write_json
from ..utils.rng import set_seed
from .budget import PermutationStream
from .checkpoints import (
    commit_checkpoint,
    finish_checkpoints,
    has_states,
    release_states,
    update_best,
)
from .interrupt import StopRequest, TrainingInterrupted, fit_lock
from .kit import FitKit
from .trainer_base import Trainer
from .windows import score_window, window_directory, window_row

logger = logging.getLogger(__name__)


def _trim_step_events(path: Path, step: int) -> None:
    """Drop the events after the checkpoint a fit resumes from (they are written again) and a torn
    last line, so every step appears once."""
    if not path.is_file():
        return
    kept, changed = [], False
    for line in path.read_bytes().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            changed = True  # a line cut by a kill
            continue
        if event.get("step", 0) > step:
            changed = True
        else:
            kept.append(line)
    if changed:
        atomic_write(path, b"".join(line + b"\n" for line in kept))


class _WindowLogs:
    """Per-step events and per-checkpoint resource readings of a fit."""

    def __init__(self, directory: Path, device: str) -> None:
        self.steps = EventLog(directory / "step_events.jsonl")
        self.resources = EventLog(directory / "resource_events.jsonl", max_records=1)
        self.device = device

    def step(self, event: dict, window: int, loader_wait: float) -> None:
        self.steps.append({**event, "window": window + 1, "loader_wait_seconds": loader_wait})

    def resources_at(self, step: int) -> None:
        self.resources.append({"step": step, **resource_reading(self.device)})

    def close(self) -> None:
        try:
            self.steps.close()
        finally:
            self.resources.close()

    def __enter__(self) -> _WindowLogs:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(frozen=True)
class _TrainingRun:
    """What every window of one fit shares: the trainer, its directory, the logs and the stop
    request."""

    trainer: Trainer
    directory: Path
    logs: _WindowLogs
    stop: StopRequest


def _build_trainer(kit: FitKit, directory: Path, *, seed: int, identity: Mapping) -> Trainer:
    """Seed, build the kit's trainer, then resume from ``latest.json`` or save step 0."""
    set_seed(seed)
    trainer = kit.build_trainer(seed, identity)
    if (directory / "latest.json").is_file():
        pointer = read_json(directory / "latest.json")
        trainer.load(directory / pointer["path"])
        _trim_step_events(directory / "step_events.jsonl", trainer.step)
        logger.info("Resumed %s at step %d", directory, trainer.step)
    else:
        commit_checkpoint(trainer, directory, window=0)
    return trainer


def _train_window(
    run: _TrainingRun, batches: Iterator[Mapping], *, window: int, milestone: int
) -> None:
    """Optimizer steps up to ``milestone``, checkpointing at the milestone or on a stop request
    (which then raises ``TrainingInterrupted`` at the committed step). The batch iterator is
    closed however the window ends."""
    trainer, logs = run.trainer, run.logs
    with contextlib.closing(batches):
        waited = time.perf_counter()
        for batch in batches:
            loader_wait = time.perf_counter() - waited
            logs.step(trainer.train_step(batch).record(), window, loader_wait)
            if trainer.step == milestone or run.stop.requested:
                logs.steps.flush()  # step events are durable before the checkpoint that covers them
                commit_checkpoint(trainer, run.directory, window=window)
                logs.resources_at(trainer.step)
                if run.stop.requested:
                    raise TrainingInterrupted(f"Stopped at committed step {trainer.step}")
            if trainer.step == milestone:
                break
            waited = time.perf_counter()


def _score_window(kit: FitKit, trainer: Trainer, directory: Path, window: int) -> dict:
    """Decode and score the kit's benchmarks at the end of a window; a finished window is read
    back, not decoded again."""
    target = window_directory(directory, window + 1)
    if (target / "summary.json").is_file():
        return read_json(target / "summary.json")
    return score_window(kit, trainer.model, window=window + 1, step=trainer.step, directory=target)


def _job_record(
    kit: FitKit,
    directory: Path,
    trainer: Trainer,
    *,
    seed: int,
    best: dict,
    last: dict,
    identity: Mapping,
    protocol_sha256: str | None,
) -> dict:
    """``job.json``: the completed fit."""
    budget = kit.budget
    summaries = [
        read_json(window_directory(directory, index) / "summary.json")
        for index in range(1, budget.windows + 1)
    ]
    return {
        "status": "complete",
        "captioner": kit.captioner,
        "method": kit.method,
        "seed": seed,
        "budget": budget.to_dict(),
        "precision": trainer.precision,
        "steps": trainer.step,
        "physical_steps": trainer.physical_steps,
        "train_seconds": trainer.physical_seconds,
        "pairs": len(kit.pairs),
        "passes_over_pairs": trainer.cursor / len(kit.pairs),
        "identity": dict(identity),
        "benchmarks": [benchmark.name for benchmark in kit.benchmarks],
        "own_benchmark": kit.benchmarks[0].name,
        "windows": [window_row(summary) for summary in summaries],
        "best": best,
        "last": last,
        "window_decode_seconds": float(sum(summary["seconds"] for summary in summaries)),
        "protocol_sha256": protocol_sha256,
    }


def _finished_job(kit: FitKit, directory: Path, seed: int) -> dict | None:
    """The job record of a finished fit, or None; a stored identity that differs only warns."""
    path = directory / "job.json"
    if not path.is_file():
        return None
    job = read_json(path)
    for key, current in kit.identity(seed).items():
        warn_if_differs(
            "training_input",
            job["identity"].get(key),
            current,
            message=f"The finished fit in {directory} was trained on other {key} than now",
            key=key,
        )
    return job


def train(
    kit: FitKit,
    directory: Path,
    *,
    seed: int,
    events: EventLog,
    protocol_sha256: str | None,
) -> dict:
    """Train (or resume) one fit to its full budget; returns the job record (``job.json``).
    ``protocol_sha256`` is the protocol record the stage required (None for a smoke profile); it
    is written into the job record. A finished fit is returned as it is, after the states a kill
    left behind are released (it never starts over)."""
    directory.mkdir(parents=True, exist_ok=True)
    finished = _finished_job(kit, directory, seed)  # only read, never locked
    if finished is not None and not has_states(directory):
        return finished
    with fit_lock(directory):
        finished = _finished_job(kit, directory, seed)  # by the lock's earlier holder
        if finished is not None:
            if has_states(directory):  # a kill after job.json left them
                release_states(directory)
            return finished
        return _train_locked(
            kit,
            directory,
            seed=seed,
            events=events,
            protocol_sha256=protocol_sha256,
        )


def _train_locked(
    kit: FitKit,
    directory: Path,
    *,
    seed: int,
    events: EventLog,
    protocol_sha256: str | None,
) -> dict:
    budget = kit.budget
    identity = kit.identity(seed)
    own = kit.benchmarks[0].name  # the source's own benchmark: the weights kept as best are its
    write_json(directory / "budget.json", budget.to_dict())
    trainer = _build_trainer(kit, directory, seed=seed, identity=identity)
    stream = PermutationStream(directory, len(kit.pairs), seed, budget)
    best = read_json(directory / "best.json") if (directory / "best.json").is_file() else None
    with contextlib.ExitStack() as resources:
        # Closed in reverse order on every exit (completion, TrainingInterrupted, an error, Ctrl-C).
        logs = resources.enter_context(_WindowLogs(directory, str(trainer.model.device)))
        batches = resources.enter_context(kit.open_batches(seed))
        stop = resources.enter_context(StopRequest())
        run = _TrainingRun(trainer, directory, logs, stop)
        for window, milestone in enumerate(budget.milestones):
            if trainer.step < milestone:
                _train_window(
                    run,
                    batches.window(
                        stream.window(window),
                        window=window,
                        first_batch=trainer.step - window * budget.steps_per_window,
                        device=trainer.model.device,
                    ),
                    window=window,
                    milestone=milestone,
                )
            summary = _score_window(kit, trainer, directory, window)
            row = window_row(summary)
            best = update_best(directory, best, trainer, row, own)
            logger.info(
                "%s window %d/%d: %s CIDEr %.4f (best %.4f at window %d)",
                kit.method,
                window + 1,
                budget.windows,
                own,
                row["CIDEr"][own],
                best["CIDEr"],
                best["window"],
            )
            events.append({"event": "window", "method": kit.method, "seed": seed, **summary})
        last = finish_checkpoints(directory, trainer, row, own)
    job = _job_record(
        kit,
        directory,
        trainer,
        seed=seed,
        best=best,
        last=last,
        identity=identity,
        protocol_sha256=protocol_sha256,
    )
    write_json(directory / "job.json", job)
    release_states(directory)  # after job.json: a kill before it resumes, never restarts
    del trainer
    torch.cuda.empty_cache()
    return job
