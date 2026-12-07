"""Stage 05: the fits of one method (one per configured seed), whatever the captioner of the profile
(``[training] captioner``: PCM-Net or SYN-ViECap).

Every fit trains the common budget (``windows * floor(SynC pairs / batch)`` optimizer
steps) and decodes the evaluated split of every benchmark of ``[evaluation] benchmarks`` after
every window (CIDEr; the first benchmark is the source's own, and its CIDEr decides which window's
weights the fit keeps as its best). The window records and the predictions are the readings: every
benchmark is read at the window its own CIDEr chooses (``evaluation.selection``), by stage 06. The
captioner's stage object (``stages.captioner``) prepares what its fits need once and builds the
kit of the arm; the loop trains from it (``training.loop``). The stage directory holds
``summary.json`` and ``data_dictionary.json`` next to the fits' ``seed_<seed>/``.
"""

from __future__ import annotations

from ..context import RunContext
from ..protocol import require_protocol
from ..registry import captioner_stage
from ..training.loop import train
from ..utils.integrity import require
from ..utils.io import read_json, read_jsonl, write_json
from ..viz.training import training_curves
from . import layout
from .benchmark_splits import require_benchmarks
from .training_fits import run_concurrent
from .training_tables import fit_row, window_table


def preflight(ctx: RunContext) -> None:
    """What the stage needs, checked by the runner before the invocation's receipt exists: the
    protocol record that lists the profile and the arm's pairs (the stage that produces them must
    be complete)."""
    require_protocol(ctx)
    layout.pairs_path(ctx, ctx.method)
    require_benchmarks(ctx)


def require_fits_of_the_record(ctx: RunContext, seeds: list[int], protocol: str | None) -> None:
    """Every finished fit of the arm was trained under the protocol record in force (``protocol``;
    None for a smoke profile). A fit of another record (the record was replaced after it, or the
    fit was trained while the profile was a smoke profile) is not a fit of this study: the stage
    would report it under the new record's hash."""
    stale = {}
    for seed in seeds:
        path = layout.fit_dir(ctx, ctx.method, seed) / "job.json"
        if path.is_file() and read_json(path).get("protocol_sha256") != protocol:
            stale[seed] = read_json(path).get("protocol_sha256")
    directories = [str(layout.fit_dir(ctx, ctx.method, seed)) for seed in stale]
    require(
        not stale,
        f"The fits of {ctx.method} of seeds {sorted(stale)} were trained under another protocol "
        f"record ({stale}) than the one in force ({protocol!r})",
        repair="Retrain them under the record in force: move these fit directories out of the run "
        f"tree (the code never deletes a fit) and run the stage again, or restore the record "
        f"they were trained under. Directories: {directories}",
    )


def run(ctx: RunContext) -> dict:
    protocol = require_protocol(ctx)
    method = ctx.method
    seeds = list(ctx.config.training.seeds)
    require_fits_of_the_record(ctx, seeds, protocol)  # before anything is prepared or trained
    captioner = captioner_stage(ctx.config)
    prepared = captioner.prepare(ctx)
    preparation = prepared.record()
    kit = captioner.fit_kit(ctx, method, prepared)
    width = min(ctx.config.training.concurrent_fits, len(seeds))
    if captioner.max_concurrent_fits is not None:
        width = min(width, captioner.max_concurrent_fits)
    unfinished = [
        seed for seed in seeds if not (layout.fit_dir(ctx, method, seed) / "job.json").is_file()
    ]
    if width > 1 and unfinished:
        # The unfinished fits train side by side in child processes; the loop below then finds
        # each job.json and only collects it (a finished fit is read here).
        run_concurrent(
            config_path=ctx.config.path,
            root=ctx.root,
            method=method,
            seeds=unfinished,
            width=width,
            log_directory=ctx.output / "logs",
        )
    jobs = {}
    for seed in seeds:
        directory = layout.fit_dir(ctx, method, seed)
        with ctx.operation("fit", method=method, seed=seed, steps=kit.budget.total_steps):
            job = train(
                kit,
                directory,
                seed=seed,
                events=ctx.events,
                protocol_sha256=protocol,
            )
        training_curves(
            list(read_jsonl(directory / "step_events.jsonl")),
            job,
            directory / "training_curves.png",
        )
        window_table(job).to_csv(directory / "window_scores.csv", index=False)
        jobs[seed] = job
    summary = {
        "captioner": captioner.name,
        "method": method,
        "protocol_sha256": protocol,
        "budget": kit.budget.to_dict(),
        "pairs": len(kit.pairs),
        **({"preparation": preparation} if preparation else {}),
        "fits": {
            str(seed): {"best": job["best"], "train_seconds": job["train_seconds"]}
            for seed, job in jobs.items()
        },
        "fit_rows": [fit_row(layout.fit_dir(ctx, method, seed), job) for seed, job in jobs.items()],
    }
    write_json(ctx.output / "summary.json", summary)
    write_json(ctx.output / "data_dictionary.json", captioner.dictionary)
    return summary
