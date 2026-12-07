"""Stage 06: one arm's readings, computed from what stage 05 stored; nothing is decoded here.

Every window of a fit stored the predictions and the CIDEr of every benchmark of ``[evaluation]
benchmarks``. This stage applies the selection rule (``evaluation.selection``) to those window
scores: per fit and benchmark the window with the highest CIDEr on the benchmark's evaluated split,
the benchmark's subsets read at the same window. It then scores the stored predictions of every
chosen window with every metric of ``[evaluation] metrics`` (and the extended metrics) and writes
the readings. No checkpoint is loaded; the CIDEr recomputed here must equal the one the fit stored
(``evaluation_scoring.score_reading``).

Per arm (``06_evaluation/<captioner>/<arm>/``, ``<captioner>`` the profile's):

``selection.json/.csv``   the chosen window of every fit and benchmark
``windows.csv``           every window of every fit in every domain (the curves)
``readings.csv``          every metric of every domain at the chosen windows, per seed and the mean
``seed_<s>/<domain>/``    ``window.json``, ``scores/`` and, for a benchmark, the extended metrics
``review/``               the fit table, the window curves and the image reuse of the arm's pairs
``summary.json``, ``data_dictionary.json``

An arm's stage needs no other arm; the arms side by side are read by the report command
(``python -m caption_curation.report``) from these per-arm records.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ..benchmarks import domains_of, parent_of
from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.pairs import Pairs
from ..data.tables import ImageTable
from ..evaluation import tables
from ..evaluation.fits import FitRecord, Fits
from ..evaluation.selection import RULE, SELECTION_METRIC, WindowChoice, choose_all
from ..metrics.coco import CaptionScores
from ..metrics.reuse import reuse_statistics
from ..protocol import require_protocol
from ..registry import method_spec
from ..utils.integrity import require
from ..utils.io import read_json, write_json
from ..viz.curation import plot_reuse
from ..viz.evaluation import plot_window_curves
from . import layout
from .benchmark_splits import EvalSplits
from .dictionaries import EVALUATION_ARM_DICTIONARY
from .evaluation_scoring import eval_resources, score_reading

logger = logging.getLogger(__name__)

# The files that mark an arm as read, written last (``readings.csv`` first) and deleted first by
# the stage, so that an arm whose stage stopped half-way is not read from old records.
FINISHED = ("readings.csv", "summary.json")
Choices = dict[int, dict[str, WindowChoice]]  # seed -> benchmark -> the chosen window
Scored = dict[int, dict[str, CaptionScores]]  # seed -> domain -> the reading


# --------------------------------------------------------------------------------------------------
# The fits
# --------------------------------------------------------------------------------------------------


def trained_under(ctx: RunContext) -> str:
    """The profile the arm's stage 05 ran with (written beside its outputs), for a repair text."""
    path = ctx.stage_directory("training", ctx.method) / "config.json"
    return read_json(path)["path"] if path.is_file() else "the profile of its stage 05"


def require_fits_of_the_profile(ctx: RunContext, fits: Fits) -> None:
    """The fits are fits of this profile and of the protocol record in force: they decoded the
    benchmarks the profile lists (the readings are read from their stored windows, so a benchmark
    added or dropped after training is refused, not read around), they have the window count the
    profile asks for, and they were trained under the record ``require_protocol`` names (None for
    a smoke profile, which accepts only fits trained as smoke fits)."""
    config = ctx.config
    benchmarks = list(config.evaluation.benchmarks)
    profile = trained_under(ctx)
    for seed, fit in fits.items():
        require(
            fit.benchmarks == benchmarks
            and fit.own_benchmark == benchmarks[0]
            and fit.best["benchmark"] == benchmarks[0],
            f"The fit {ctx.method}:{seed} decoded {fit.benchmarks} and kept its best window on "
            f"{fit.best['benchmark']}; the profile lists {benchmarks}",
            repair=f"Run stage 06 with the profile the fits were trained under ({profile}), or "
            "train the arm again under this profile",
        )
    windows = {seed: fit.window_count for seed, fit in fits.items()}
    require(
        set(windows.values()) == {config.training.windows},
        f"The fits of {ctx.method} have {windows} windows; the profile trains "
        f"{config.training.windows}",
        repair=f"Run stage 06 with the profile the fits were trained under ({profile}), or train "
        "the arm again under this profile",
    )
    protocol = require_protocol(ctx)
    recorded = {seed: fit.protocol_sha256 for seed, fit in fits.items()}
    require(
        set(recorded.values()) == {protocol},
        f"The fits of {ctx.method} were trained under the protocol records {recorded}; the record "
        f"in force is {protocol!r}",
        repair="Train the arm again under the record in force (stage 05 refuses finished fits of "
        f"another record: move their directories away first), or restore the record they were "
        f"trained under (their profile: {profile})",
    )


def finished_fits(ctx: RunContext) -> Fits:
    """The complete fit of every configured seed, by seed. Stage 06 of an arm runs after its stage
    05: a missing or unfinished fit is refused, and so is a fit that is not a fit of this profile
    and of the protocol record in force (``require_fits_of_the_profile``)."""
    fits: Fits = {}
    missing = []
    for seed in ctx.config.training.seeds:
        job_path = layout.fit_dir(ctx, ctx.method, seed) / "job.json"
        job = read_json(job_path) if job_path.is_file() else {}
        if job.get("status") == "complete":
            fits[seed] = FitRecord.from_job(job, job_path.parent)
        else:
            missing.append(seed)
    require(
        not missing,
        f"Stage 06 of {ctx.method} runs after its stage 05: the fits of seeds {missing} are "
        "not complete",
        repair=f"Run the training stage of {ctx.method} first",
    )
    require_fits_of_the_profile(ctx, fits)
    return fits


def image_count(ctx: RunContext, method: str) -> int:
    """The images the arm's pairs can use: the SD pool plus the renders its stage 04 added (image
    row = pool size + row of the arm's ``features`` view)."""
    pool = len(ImageTable.load(layout.prepare_dir(ctx) / layout.TABLES))
    if method_spec(method).producer != "pairing":
        return pool
    renders = FeatureStore.open(ctx.require("pairing", method) / layout.FEATURES)
    if "clip_global" not in renders.index["arrays"]:  # an arm without renders: an empty view
        return pool
    return pool + len(renders["clip_global"])


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------


def select(ctx: RunContext, fits: Fits) -> Choices:
    """Apply the selection rule to the stored window scores of every fit and write
    ``selection.json``, ``selection.csv`` and ``windows.csv``. The window chosen on the source's
    own benchmark must be the one the fit kept as its best (the weights file it recorded)."""
    benchmarks = ctx.config.evaluation.benchmarks
    own = benchmarks[0]
    choices: Choices = {}
    for seed, fit in fits.items():
        choices[seed] = choose_all(fit.windows, benchmarks)
        require(
            choices[seed][own].window == fit.best["window"],
            f"The window chosen on {own} for {fit.method}:{seed} is "
            f"{choices[seed][own].window}, the fit kept window {fit.best['window']} as its best",
            repair="Train the fit again; its window scores and its best window disagree",
        )
    first = next(iter(fits.values()))
    arm = {"arm": ctx.method, "captioner": first.captioner}
    write_json(
        ctx.output / "selection.json",
        {
            "rule": RULE,
            "metric": SELECTION_METRIC,
            **arm,
            "windows": first.window_count,
            "protocol_sha256": first.protocol_sha256,
            "fits": {
                str(seed): {
                    name: {"window": c.window, "step": c.step, SELECTION_METRIC: c.CIDEr}
                    for name, c in by_benchmark.items()
                }
                for seed, by_benchmark in choices.items()
            },
        },
    )
    pd.DataFrame(
        [
            {
                **arm,
                "seed": seed,
                "benchmark": name,
                "window": c.window,
                "step": c.step,
                SELECTION_METRIC: c.CIDEr,
            }
            for seed, by_benchmark in choices.items()
            for name, c in by_benchmark.items()
        ]
    ).to_csv(ctx.output / "selection.csv", index=False)
    pd.DataFrame(
        [
            {
                **arm,
                "seed": seed,
                "window": row["window"],
                "step": row["step"],
                "domain": domain,
                SELECTION_METRIC: value,
            }
            for seed, fit in fits.items()
            for row in fit.windows
            for domain, value in row[SELECTION_METRIC].items()
        ]
    ).to_csv(ctx.output / "windows.csv", index=False)
    return choices


# --------------------------------------------------------------------------------------------------
# Review
# --------------------------------------------------------------------------------------------------


def review(ctx: RunContext, fits: Fits, choices: Choices) -> dict:
    """The fit table, the window curves of every domain and the image reuse of the arm's pairs."""
    output = ctx.output / "review"
    rows = [
        {
            "method": fit.method,
            "seed": seed,
            "windows": fit.window_count,
            "chosen": {
                name: {"window": c.window, "step": c.step, SELECTION_METRIC: c.CIDEr}
                for name, c in choices[seed].items()
            },
            "pairs": fit.pairs,
            "train_seconds": fit.train_seconds,
        }
        for seed, fit in fits.items()
    ]
    for domain in domains_of(ctx.config.evaluation.benchmarks):
        benchmark = parent_of(domain)[0].name
        plot_window_curves(
            {
                (fit.method, seed): [
                    {"window": row["window"], SELECTION_METRIC: row[SELECTION_METRIC][domain]}
                    for row in fit.windows
                ]
                for seed, fit in fits.items()
            },
            output / f"curves_{domain}.png",
            domain=domain,
            chosen={
                (fit.method, seed): choices[seed][benchmark].window for seed, fit in fits.items()
            },
        )
    tables.fit_table(rows).to_csv(output / "fits.csv", index=False)
    pairs = Pairs.load(layout.pairs_path(ctx, ctx.method))
    reuse = reuse_statistics(pairs.image_row, num_images=image_count(ctx, ctx.method))
    tables.reuse_table({ctx.method: reuse}).to_csv(output / "reuse.csv", index=False)
    plot_reuse({ctx.method: reuse}, output / "reuse.png")
    write_json(output / "review.json", {"fits": rows, "reuse": {ctx.method: reuse.summary()}})
    return {"fits": rows}


# --------------------------------------------------------------------------------------------------
# Scores and readings
# --------------------------------------------------------------------------------------------------


def score(ctx: RunContext, fits: Fits, choices: Choices) -> Scored:
    """Every domain of every fit scored at the window of its benchmark (saved parts are reused, so
    a resumed stage computes only what is missing)."""
    splits, resources = EvalSplits(ctx), eval_resources(ctx)
    scored: Scored = {}
    for seed, fit in fits.items():
        scored[seed] = {}
        for domain in domains_of(ctx.config.evaluation.benchmarks):
            choice = choices[seed][parent_of(domain)[0].name]
            scored[seed][domain] = score_reading(ctx, fit, domain, choice, splits, resources)
            logger.info(
                "%s:%d %s at window %d: %s",
                fit.method,
                seed,
                domain,
                choice.window,
                {k: round(v, 4) for k, v in scored[seed][domain].corpus.items()},
            )
    resources.release()
    return scored


def readings(ctx: RunContext, fits: Fits, choices: Choices, scored: Scored) -> pd.DataFrame:
    """``readings.csv``: every metric of every domain of every fit at its chosen window (native
    scale) and, as the seed ``mean``, the mean over the seeds of the per-seed values; the mean has
    no window or step of its own."""
    first = next(iter(fits.values()))
    rows: list[dict[str, Any]] = []
    for seed, by_domain in scored.items():
        for domain, result in by_domain.items():
            choice = choices[seed][parent_of(domain)[0].name]
            rows += [
                {
                    "arm": ctx.method,
                    "captioner": first.captioner,
                    "seed": seed,
                    "domain": domain,
                    "window": choice.window,
                    "step": choice.step,
                    "metric": metric,
                    "value": value,
                }
                for metric, value in result.corpus.items()
            ]
    per_seed = pd.DataFrame(rows)
    mean = (
        per_seed.groupby(["arm", "captioner", "domain", "metric"], sort=False)["value"]
        .mean()
        .reset_index()
        .assign(seed="mean", window=pd.NA, step=pd.NA)
    )
    frame = pd.concat([per_seed, mean[per_seed.columns]], ignore_index=True)
    frame = frame.astype({"window": "Int64", "step": "Int64"})
    frame.to_csv(ctx.output / "readings.csv", index=False)
    return frame


# --------------------------------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------------------------------


def preflight(ctx: RunContext) -> Fits:
    """What the stage needs, checked by the runner before the invocation's receipt exists: the
    arm's stage 05 complete for every seed."""
    return finished_fits(ctx)


def run(ctx: RunContext) -> dict:
    """Select, score and read the arm's fits. The arm counts as read only when ``readings.csv``
    and ``summary.json`` exist (``FINISHED``): both are deleted first, so a rerun that stops
    half-way leaves no old readings beside its new selection and its partly scored readings."""
    fits = preflight(ctx)
    for name in FINISHED:
        (ctx.output / name).unlink(missing_ok=True)
    choices = select(ctx, fits)
    summary: dict[str, Any] = {"review": review(ctx, fits, choices)}
    scored = score(ctx, fits, choices)
    frame = readings(ctx, fits, choices, scored)
    first = next(iter(fits.values()))
    summary |= {
        "arm": ctx.method,
        "captioner": first.captioner,
        "seeds": list(fits),
        "windows": first.window_count,
        "protocol_sha256": first.protocol_sha256,
        "benchmarks": list(ctx.config.evaluation.benchmarks),
        "domains": domains_of(ctx.config.evaluation.benchmarks),
        "readings": {"rows": len(frame), "metrics": list(frame["metric"].unique())},
    }
    write_json(ctx.output / "summary.json", summary)
    write_json(ctx.output / "data_dictionary.json", EVALUATION_ARM_DICTIONARY)
    return summary
