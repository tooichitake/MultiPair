"""Several fits of one method at the same time: one child process per fit.

``[training] concurrent_fits`` > 1 makes stage 05 start the fits of the seeds side by side instead
of one after the other. Each child is a normal fit (``python -m caption_curation.stages.
training_fits`` builds the kit of the method with the profile's captioner and calls
``training.loop.train``), so a fit is the
same computation, with the same checkpoints, resume rules and per-step records, whether it runs
alone or with others. The parent only starts, supervises and collects: every fit writes its own
``job.json``, and the stage then reads the finished fits exactly as in the one-at-a-time case.

Several fits gain speed because the direct loader (no worker processes) delivers batches faster
than one fit consumes them; the GPU itself is the limit once the batches arrive. Interrupting
(Ctrl-C or SIGTERM) is forwarded; every child finishes its current optimizer step, writes a
checkpoint and stops, and the next run resumes each fit from its own ``latest.json``.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from ..context import open_context
from ..protocol import require_protocol
from ..registry import captioner_stage
from ..training.loop import train
from ..utils.event_log import FORMAT
from ..utils.integrity import WarningLog, require
from . import layout

logger = logging.getLogger(__name__)

POLL_SECONDS = 2.0


def child_command(config_path: str, root: Path, method: str, seed: int) -> list[str]:
    """The command line of the child that trains one fit."""
    return [
        sys.executable, "-m", "caption_curation.stages.training_fits",
        "--config", config_path, "--root", str(root), "--method", method,
        "--seed", str(seed),
    ]  # fmt: skip


def run_concurrent(
    *,
    config_path: str,
    root: Path,
    method: str,
    seeds: Sequence[int],
    width: int,
    log_directory: Path,
) -> None:
    """Train the fits of ``seeds`` with at most ``width`` of them running at once.

    Raises when a child fails (the others are asked to stop at a committed step first)."""
    require(width >= 1, "concurrent_fits must be at least 1", repair="Check [training]")
    log_directory.mkdir(parents=True, exist_ok=True)
    waiting = list(seeds)
    running: dict[int, subprocess.Popen] = {}
    failed: dict[int, int] = {}
    logs = []

    def start(seed: int) -> None:
        command = child_command(config_path, root, method, seed)
        log = (log_directory / f"fit-{seed}.log").open("ab")  # closed in `finally`
        logs.append(log)
        # A session of its own: the notebook engine kills the process group of its kernel when the
        # stage is interrupted, which would take the children before they write their checkpoint.
        running[seed] = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        logger.info("Started the fit of seed %d (pid %d)", seed, running[seed].pid)

    stopped: set[int] = set()  # fits that already got the stop signal

    def stop_all(signum: int = signal.SIGTERM) -> None:
        # Once per fit: a second SIGTERM makes a fit stop at once, before its checkpoint
        # (``StopRequest``), and a fit that was stopped exits nonzero, which would otherwise make
        # the loop below signal the remaining fits again.
        for seed, process in running.items():
            if seed not in stopped and process.poll() is None:
                process.send_signal(signum)
                stopped.add(seed)

    def terminate(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt  # a SIGTERM of the stage is forwarded like a Ctrl-C

    previous_handler = None
    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        while waiting or running:
            while waiting and len(running) < width and not failed:
                start(waiting.pop(0))
            time.sleep(POLL_SECONDS)
            for seed, process in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[seed]
                logger.info("The fit of seed %d ended with exit code %d", seed, code)
                if code != 0:
                    failed[seed] = code
                    stop_all()  # let the others stop at a committed step
            if failed and not running:
                break
    except BaseException:
        stop_all()
        for process in running.values():
            process.wait()
        raise
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)
        for log in logs:
            log.close()
    if failed:
        raise RuntimeError(
            f"Fits failed or were stopped (seed: exit code) {failed}; logs in {log_directory}. "
            "Run the stage again with --resume: every fit continues from its last checkpoint."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one fit of a method (a concurrent child).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=FORMAT)
    os.environ.setdefault("CAPTION_CURATION_ROOT", args.root)
    ctx = open_context(args.config, "training", args.method, resume=True, root=Path(args.root))
    WarningLog.bind(ctx.output / "warnings.jsonl")  # one appended line per warning
    protocol = require_protocol(ctx)
    captioner = captioner_stage(ctx.config)
    kit = captioner.fit_kit(ctx, args.method, captioner.prepare(ctx))
    with ctx.operation(
        "fit",
        method=args.method,
        seed=args.seed,
        steps=kit.budget.total_steps,
        concurrent=True,
    ):
        train(
            kit,
            layout.fit_dir(ctx, args.method, args.seed),
            seed=args.seed,
            events=ctx.events,
            protocol_sha256=protocol,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
