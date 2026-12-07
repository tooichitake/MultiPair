"""One reading of a fit: the window the selection rule chose, scored from its stored predictions.

A reading is a fit's captions in one domain (a benchmark or a subset of one) at the window chosen
for the domain's benchmark. Stage 06 decodes nothing and loads no checkpoint: the captions are
``windows/window_NN/<benchmark>/predictions.jsonl`` of the fit, and a subset reads the rows of its
images from its benchmark's file and scores them as a corpus of those images alone, as the window
scorer does. The recomputed CIDEr must equal the one the fit stored for that window and domain
exactly: a prediction file that does not reproduce it is corrupt.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..benchmarks import parent_of
from ..context import RunContext
from ..evaluation.fits import FitRecord
from ..evaluation.scoring import (
    EvalResources,
    extended_complete,
    extended_metrics,
    score_predictions,
    write_extended,
)
from ..evaluation.selection import SELECTION_METRIC, WindowChoice
from ..evaluation.splits import EvalSplit
from ..metrics.coco import CaptionScores
from ..utils.integrity import require, sha256_file, warn
from ..utils.io import read_json, read_jsonl, write_json
from . import layout
from .benchmark_splits import EvalSplits


def eval_resources(ctx: RunContext) -> EvalResources:
    """What every reading shares, created on first use (a run whose scores are all saved loads
    none of it)."""
    return EvalResources(
        tables_directory=layout.prepare_dir(ctx) / layout.TABLES,
        category_share_file=layout.prepare_dir(ctx) / layout.TABLES / layout.CATEGORY_SHARE,
        models=ctx.config.models,
        root=ctx.root,
        device=ctx.config.experiment.device,
    )


def stored_cider(fit: FitRecord, window: int, domain: str) -> float:
    """The CIDEr the fit recorded for ``domain`` at ``window`` (its ``job.json``)."""
    row = next(row for row in fit.windows if row["window"] == window)
    return row[SELECTION_METRIC][domain]


def prediction_rows(path: Path, split: EvalSplit, *, subset: str | None, domain: str) -> list[dict]:
    """The stored predictions of a domain: every row of its benchmark's file, or for a subset the
    rows of the subset's images."""
    rows = list(read_jsonl(path))
    if subset is not None:
        wanted = set(split.image_ids)
        rows = [row for row in rows if row["image_id"] in wanted]
    require(
        [row["image_id"] for row in rows] == split.image_ids,
        f"{path} does not hold one prediction for every image of {domain}, in image order",
        repair="Train the fit again; its stored predictions are incomplete",
    )
    return rows


def bind_reading(target: Path, record: dict) -> None:
    """Tie the reading's directory to the predictions it is computed from. A directory made from
    other predictions or another window (a retrained fit) is cleared with a warning; the same ones
    keep its saved parts, so that a resumed stage computes only what is missing."""
    path = target / "window.json"
    if path.is_file():
        if read_json(path) == record:
            return
        warn("reading", "A saved reading was made from other predictions; scored again", path=path)
        shutil.rmtree(target)
    write_json(path, record)


def score_reading(
    ctx: RunContext,
    fit: FitRecord,
    domain: str,
    choice: WindowChoice,
    splits: EvalSplits,
    resources: EvalResources,
) -> CaptionScores:
    """Every metric of ``[evaluation] metrics`` (and, for a benchmark, the extended metrics) of one
    fit in one domain at ``choice``, the window of the domain's benchmark; saved under
    ``seed_<seed>/<domain>/``. ``window.json`` names the window and the predictions' hash; the
    scores and the extended metrics are reused while it still matches."""
    evaluation = ctx.config.evaluation
    spec, subset = parent_of(domain)
    source = layout.window_benchmark_dir(fit.directory, choice.window, spec.name)
    path = source / "predictions.jsonl"
    require(
        path.is_file(),
        f"The stored predictions of {fit.method}:{fit.seed} for {domain} at window {choice.window} "
        f"are missing: {path}",
        repair="Train the fit again (or restore its windows/ directory); stage 06 reads the "
        "predictions stage 05 stored",
    )
    target = layout.reading_dir(ctx.output, fit.seed, domain)
    bind_reading(
        target,
        {
            "benchmark": spec.name,
            "domain": domain,
            "window": choice.window,
            "step": choice.step,
            "predictions": str(path.relative_to(ctx.root)),
            "predictions_sha256": sha256_file(path),
        },
    )
    scores_directory = target / "scores"
    extended_wanted = evaluation.extended_metrics and subset is None
    rows: list[dict] | None = None
    if (scores_directory / "corpus.json").is_file():
        result = CaptionScores.load(scores_directory)
    else:
        split = splits[domain]
        rows = prediction_rows(path, split, subset=subset, domain=domain)
        result = score_predictions(rows, split, evaluation.metrics)
        if scores_directory.exists():  # an interrupted save: scored again
            shutil.rmtree(scores_directory)
        result.save(scores_directory)
    require_stored_cider(fit, choice, domain, result)
    if extended_wanted and not extended_complete(target):
        split = splits[domain]
        rows = rows or prediction_rows(path, split, subset=subset, domain=domain)
        write_extended(
            target,
            rows,
            extended_metrics(
                rows, split, resources, np.asarray(result.per_image[SELECTION_METRIC])
            ),
        )
    return result


def require_stored_cider(
    fit: FitRecord, choice: WindowChoice, domain: str, result: CaptionScores
) -> None:
    """The CIDEr recomputed from the stored predictions equals the one the fit recorded at the
    window, exactly (both are the same sum over the same captions and references)."""
    recomputed = result.corpus.get(SELECTION_METRIC)
    stored = stored_cider(fit, choice.window, domain)
    require(
        recomputed is not None and float(recomputed) == stored,
        f"The {SELECTION_METRIC} of {fit.method}:{fit.seed} on {domain} at window {choice.window} "
        f"is {recomputed!r} from its stored predictions, the fit recorded {stored!r}",
        repair="The stored predictions of the window are not the ones the fit scored (a doctored "
        "or replaced file), or this stage ran with another pycocoevalcap, Java or PTB tokenizer "
        "than stage 05 did (another machine or an environment update): restore the predictions "
        "or the environment, or train the fit again; "
        f"[evaluation] metrics must contain {SELECTION_METRIC}",
    )
