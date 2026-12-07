"""The analysis of the selection, written by the stage of the arm that renders every caption.

That arm knows the gain of a render over the pool picture for every caption of the source (its
``metrics/render_gain.npz``), so it can measure how much of the summed gain the main arm's render
set, the random-selection arm's render set and the orderings of ``selection.analysis`` capture at
the main arm's budget. Both sets are served again by the function stage 04 serves them with
(``pairing_render_set.render_set``, with the recipe of the arm: ``registry.main_selection`` and
``registry.random_selection``), from the products of stages 02 and 03; the main recipe's groups are
also served from random orders (``pairing_render_set.group_server``).

Written once, ``selection_analysis.json`` last, and read back on a restart (unless it was made with
other draws, seed or orderings than the module's: it is then measured again):
``metrics/selection_analysis.json``, ``captured_curve.csv`` and ``gain_hist.csv``. The record
carries the identity of the main set and of the stage-03 order it measured; when the main arm's
stage 04 exists, both are compared with the values it stored and a difference warns (hash policy).
"""

from __future__ import annotations

import numpy as np

from ..context import RunContext, stage_complete
from ..registry import MAIN_METHOD, main_selection, random_selection
from ..selection.analysis import GainInputs, analyse, is_current
from ..utils.integrity import require, warn_if_differs
from ..utils.io import load_npz, read_json, write_csv, write_json
from . import layout
from .layout import METRICS
from .pairing_inputs import Inputs
from .pairing_render_set import (
    best_round_trip,
    group_server,
    learned_order,
    render_set,
    stage_pilot,
)

ANALYSIS_FILE = "selection_analysis.json"


def by_caption_row(ctx: RunContext, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The gain and the pool-picture fit of every caption of the source, in caption order, from
    the arm's ``render_gain.npz`` (which lists the caption rows of its renders: every caption
    exactly once)."""
    path = ctx.output / METRICS / "render_gain.npz"
    columns = load_npz(path)
    rows = np.asarray(columns["caption_row"], dtype=np.int64)
    require(
        len(rows) == count,
        f"The render gain of {ctx.method} covers {len(rows)} of {count} captions",
        repair="Run the analysis in the arm that renders every caption",
    )
    require(
        bool(rows.min() >= 0 and rows.max() < count and (np.bincount(rows) == 1).all()),
        f"{path} does not list every caption row of the source exactly once",
        repair=f"Rerun the pairing stage of {ctx.method}",
    )
    gain, fit_sd = np.full(count, np.nan), np.full(count, np.nan)
    gain[rows] = columns["gain"]
    fit_sd[rows] = columns["fit_sd"]
    require(
        bool(np.isfinite(gain).all() and np.isfinite(fit_sd).all()),
        f"{path} holds a gain or a fit that is not a number",
        repair=f"Rerun the pairing stage of {ctx.method}",
    )
    return gain, fit_sd


def compare_with_main_arm(ctx: RunContext, summary: dict) -> None:
    """Warn when the set or the order the analysis measured is not the one the main arm's stage 04
    stored (stage 03 or ``[selection]`` changed in between). Nothing to compare before the main
    arm's stage 04 exists."""
    directory = ctx.stage_directory("pairing", MAIN_METHOD)
    if not stage_complete(directory):
        return
    stored = {
        "repair_sha256": read_json(directory / layout.IDENTITY)["render_rows_sha256"],
        "order_sha256": read_json(directory / "summary.json")["pool"]["priority"]["order_sha256"],
    }
    for name, expected in stored.items():
        warn_if_differs(
            "selection_analysis",
            expected,
            summary[name],
            message=f"The analysis of {ctx.method} measured another {name.removesuffix('_sha256')}"
            f" than the stage 04 of {MAIN_METHOD} stored",
            field=name,
        )


def selection_analysis(ctx: RunContext, inputs: Inputs) -> dict:
    """``metrics/selection_analysis.json`` (returned), ``captured_curve.csv`` and
    ``gain_hist.csv`` of the arm's render gain against the main recipe's set, the random-selection
    arm's set and the registered orderings."""
    directory = ctx.output / METRICS
    if (directory / ANALYSIS_FILE).is_file():
        stored = read_json(directory / ANALYSIS_FILE)
        if is_current(stored):
            return stored
    texts = inputs.captions.texts
    count = len(texts)
    gain, fit_sd = by_caption_row(ctx, count)
    ranking = layout.selection_dir(ctx) / layout.RANKING
    main = main_selection()
    serve = group_server(ctx, main, texts, best_round_trip(ctx, count))
    result = analyse(
        GainInputs(
            gain=gain,
            fit_sd=fit_sd,
            predicted=np.load(ranking / layout.PREDICTED_GAIN_FILE),
            score=np.load(ranking / layout.SCORE_FILE),
            order=learned_order(ctx, count),
            words=np.asarray([len(text.split()) for text in texts], dtype=np.int64),
            pilot=stage_pilot(ctx),
            share=main.share,
            repair=render_set(ctx, main, texts).rows,
            random_arm=render_set(ctx, random_selection(), texts).rows,
            groups=lambda order: serve(order).rows,
        )
    )
    compare_with_main_arm(ctx, result.summary)
    write_csv(directory / "captured_curve.csv", result.curve)
    write_csv(directory / "gain_hist.csv", result.histogram)
    write_json(directory / ANALYSIS_FILE, result.summary)  # last
    return result.summary
