"""Stage 03: which captions get a FLUX.2-klein-4B render (once per source, for every arm).

A pilot of ``[selection] pilot_size`` uniformly drawn captions is rendered (the render bank draws
only what it lacks: the COCO bank covers every caption, so nothing is drawn there) and labelled
with the gain its render brings, ``cos(caption, render) - cos(caption, SD picture)`` in SigLIP2. A
ridge regression on 101 render-free features of the stage-02 products and the caption's SigLIP2
text vector predicts the gain of every caption; the rank-sum score of ``selection.score`` orders
all captions best first (the learned order). The priority selector of stage 04 serves that order in
groups (``selection.priority``) up to the arm's share (``recipes.SelectionRecipe.share``). The stage
only checks that its pilot fits the render count of every arm the profile trains that reads the
ranking.

Sections, each written once and read back on a restart (the order is the data flow):

1. ``pilot/rows.npy``                    the pilot's caption rows
2. ``pilot/labels.npz``                  the pilot's renders (drawn if missing), the two cosines and
                                         the gain; ``pilot/renders.json``, ``pilot/renders/`` (the
                                         pilot's view of the render bank)
3. ``features.npz``, ``columns.json``    the 101 render-free features of every caption;
                                         ``typicality.npz`` the fitted k-means and PCA spaces
4. ``model/``                            the fitted ridge (``model.json``, ``model.npz``); the gate
                                         is its leave-one-out R2 against ``[selection] min_r2``
5. ``ranking/``                          ``predicted_gain.npy``, ``score.npy`` and ``order.npy``
                                         (all caption rows, best first)
6. ``summary.json``, ``figures/``        the gates and the pilot

``identity.json`` binds the directory to the settings that make its products: a restart with
another pilot, seed or selector setting stops with the way out (the ranking does not depend on
the share, and each arm's pairing stage binds its own; nor is the seed of the random selector,
which only the arm ``repair_random`` uses, in its own pairing identity).
The check runs in ``preflight``, before the invocation's receipt exists, so a refused start leaves
the receipt of a finished stage ``complete``.

The gates of the plan (section 6) are recorded in ``summary.json``: SEL (the leave-one-out R2 of
the pilot) and R (the pilot's renders are in the bank, 100 of their files hash as the table says, no
failed slot).
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict

import numpy as np

from ..assignment.knee import flow_settings
from ..config import FLUX_4B, Config, SelectionConfig, to_dict
from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.pairs import kept_count
from ..data.tables import CaptionTable
from ..registry import method_spec
from ..selection.features import FeatureInputs, FeatureTable, compute_features
from ..selection.pilot import check_pilot, gain_labels, sample_pilot
from ..selection.regressor import GainRegressor
from ..selection.score import ranking, score_table
from ..utils.integrity import ordered_strings_sha256, require
from ..utils.io import load_npz, read_json, save_npy, save_npz, write_json
from ..viz.selection import plot_selection
from . import layout
from .dictionaries import SELECTION_DICTIONARY
from .layout import (
    MODEL,
    PILOT,
    PILOT_ROWS,
    PREDICTED_GAIN_FILE,
    RANKING,
    RANKING_FILE,
    SCORE_FILE,
    bind_identity,
    check_identity,
    pool_features,
    pool_tables,
    whole_file,
)
from .renders import ensure_and_verify_renders, render_bank
from .selection_tables import figure_path

# Identity string of the stage-03 products (it enters the stage identity): the 101-feature table
# # of the r21 selector: the string names the table, not a revision.
SCHEMA = "selection-v1"
PILOT_RENDERS = "renders"
# SelectionConfig fields that do not change what the stage writes: the seed of the random selector
# (only the random arm draws with it, and its pairing identity holds it), the two shares of the
# priority selector (only an arm of that selector reads them, in stage 04, and its pairing identity
# holds them), the gates and the block size.
_NOT_IDENTITY = (
    "random_seed",
    "poor_match_share",
    "poor_match_pool_share",
    "chunk_rows",
    "min_r2",
)
REPAIR = (
    "Use the settings the stage was started with, or delete 03_selection to select "
    "again (the arms' pairing directories that read it must be deleted with it)"
)


# --------------------------------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------------------------------


def source_min_score(ctx: RunContext) -> float:
    """The source's ``min_score``: the lowest round-trip score ``sync`` keeps in stage 02 (COCO:
    0.75390625). It is the minimum round-trip score of the feature columns that count served
    captions."""
    return layout.sync_min_score(ctx.require("features_assignment"))


def stage_identity(
    ctx: RunContext, captions: CaptionTable, pool_sha256: str, min_score: float
) -> dict:
    """What every product of the stage depends on: the selector settings, the render recipe, the
    stage-02 products it reads (their settings and ``min_score``) and the source's captions and
    pool."""
    config = ctx.config
    selection = {
        key: value for key, value in to_dict(config.selection).items() if key not in _NOT_IDENTITY
    }
    render = to_dict(config.render)
    for key in ("bank_directory", "chunk_size"):
        render.pop(key)
    execution = config.render_execution
    return {
        "schema": SCHEMA,
        "selection": selection,
        "render": render,
        "render_transformer": [
            execution.transformer_variant,
            execution.transformer_repo,
            execution.transformer_revision,
            execution.transformer_file,
        ],
        "stage_02": {
            "min_score": min_score,
            "assignment": flow_settings(),
            "keep_ratio": config.sync.keep_ratio,
        },
        "forward_k": config.sync.forward_k,
        "reverse_k": config.sync.reverse_k,
        "siglip_revision": config.models.siglip_revision,
        "sbert_revision": config.models.sbert_revision,
        "captions_sha256": ordered_strings_sha256(captions.texts),
        "caption_ids_sha256": ordered_strings_sha256(captions.ids),
        "pool_images_sha256": pool_sha256,
    }


# --------------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------------


def pilot_rows(ctx: RunContext, num_captions: int) -> np.ndarray:
    """Section 1: the pilot's caption rows (ascending), drawn once."""
    selection = ctx.config.selection
    path = ctx.output / PILOT / PILOT_ROWS
    if path.is_file():
        return np.load(path)
    rows = sample_pilot(num_captions, selection.pilot_size, selection.pilot_seed)
    check_pilot(rows, num_captions, pilot_limit(ctx.config, num_captions))
    save_npy(path, rows)
    return rows


def pilot_labels(
    ctx: RunContext, rows: np.ndarray, captions: CaptionTable, store: FeatureStore
) -> dict[str, np.ndarray]:
    """Section 2: the gain of every pilot caption. The renders are drawn here if the bank lacks
    them; the labels are written last, so their presence marks the section as done."""
    directory = ctx.output / PILOT
    path = directory / "labels.npz"
    if path.is_file():
        return load_npz(path)
    bank = render_bank(ctx, FLUX_4B)
    report = ensure_and_verify_renders(ctx, bank, rows, captions, FLUX_4B)
    write_json(directory / "renders.json", report)
    bank.view(rows, directory / PILOT_RENDERS)
    renders = FeatureStore.open(directory / PILOT_RENDERS)["siglip_image"]
    labels = gain_labels(
        store["siglip_text"].take(rows),
        store["siglip_image"].take(rows),
        renders.take(np.arange(len(rows))),
    )
    save_npz(
        path,
        caption_row=rows,
        fit_sd=labels.fit_sd,
        fit_render=labels.fit_render,
        gain=labels.gain,
    )
    return load_npz(path)


def feature_table(
    ctx: RunContext,
    captions: CaptionTable,
    store: FeatureStore,
    settings: SelectionConfig,
    min_score: float,
) -> FeatureTable:
    """Section 3: the 101 render-free features of every caption from the stage-02 products;
    ``min_score`` is the source's (the bar of the columns that count served captions)."""
    path = ctx.output / "features.npz"
    if path.is_file():
        return FeatureTable.load(path)
    stage02 = ctx.require("features_assignment")
    inputs = FeatureInputs.from_frontend_files(
        stage02 / layout.PREFIX,
        {
            "sbert": whole_file(store, "sbert_text"),
            "sigtext": whole_file(store, "siglip_text"),
            "sigimg": whole_file(store, "siglip_image"),
        },
        layout.method_dir(stage02, "flow") / "pairs.npz",
        captions.texts,
        min_score=min_score,
        chunk_rows=settings.chunk_rows,
    )
    table, spaces = compute_features(inputs, settings)
    save_npz(
        ctx.output / "typicality.npz",
        **{
            f"{space}.{name}": array
            for space, fit in spaces.items()
            for name, array in fit.arrays().items()
        },
    )
    write_json(ctx.output / "columns.json", list(table.names))
    table.save(path)  # last: its presence marks the section as done
    return table


def gain_model(
    ctx: RunContext,
    table: FeatureTable,
    store: FeatureStore,
    labels: dict[str, np.ndarray],
    selection: SelectionConfig,
) -> GainRegressor:
    """Section 4: the ridge fitted on the pilot; the leave-one-out R2 gate is checked every start
    (so a lowered ``min_r2`` takes effect on a restart)."""
    directory = ctx.output / MODEL
    if (directory / "model.json").is_file():
        model = GainRegressor.load(directory)
    else:
        model = GainRegressor.fit(
            table, store["siglip_text"], labels["caption_row"], labels["gain"], selection
        )
        model.save(directory)
    # the stored model carries the settings it was fitted with; the gate is today's
    model.config = dataclasses.replace(model.config, min_r2=selection.min_r2)
    model.check()
    return model


def caption_ranking(
    ctx: RunContext,
    table: FeatureTable,
    store: FeatureStore,
    model: GainRegressor,
    selection: SelectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Section 5: the predicted gain, the rank-sum score and the ranking of every caption."""
    directory = ctx.output / RANKING
    done = directory / RANKING_FILE
    if done.is_file():
        return np.load(directory / PREDICTED_GAIN_FILE), np.load(done)
    predicted = model.predict(table, store["siglip_text"])
    score = score_table(table, predicted, selection)
    order = ranking(score)
    require(
        bool(np.array_equal(np.sort(order), np.arange(len(table)))),
        "The ranking is not a permutation of the caption rows",
        repair="Check the feature table and the scores for NaN rows, then delete 03_selection",
    )
    save_npy(directory / PREDICTED_GAIN_FILE, predicted)
    save_npy(directory / SCORE_FILE, score)
    save_npy(done, order)  # last
    return predicted, order


# --------------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------------


def pilot_limit(config: Config, num_captions: int) -> int:
    """The most captions the pilot may have: the pilot's renders are inside the render count of
    every arm that reads the ranking, so it must fit the smallest share among the arms ``[training]
    methods`` trains (the source's captions when the profile trains none). Stage 03 is shared by the
    profiles of a source: the profile that runs it first decides this limit and the gate recorded
    in its summary; the limit never changes the pilot, only whether the stage starts."""
    shares = []
    for name in config.training.methods:
        recipe = method_spec(name).pairing
        if recipe is not None and recipe.selection.needs_selection:
            shares.append(float(recipe.selection.share))
    return kept_count(num_captions, min(shares)) if shares else num_captions


def render_gate(report: dict | None, pilot: int) -> dict:
    """Gate R for the pilot's renders: every one is in the bank (``ensure_renders`` raised
    otherwise), how many files were hashed again, and the failed slots."""
    if report is None:
        return {"computed": False, "reason": "no render record (the stage restarted from labels)"}
    return {
        "computed": True,
        "pilot_renders": pilot,
        "covered_before": report["covered"],
        "drawn": report["drawn"],
        "failed_slots": len(report["failed"]),
        "verified_pictures": report["verified_pictures"],
    }


def summarize(
    ctx: RunContext,
    rows: np.ndarray,
    labels: dict[str, np.ndarray],
    model: GainRegressor,
    predicted: np.ndarray,
    order: np.ndarray,
    table: FeatureTable,
) -> dict:
    selection = ctx.config.selection
    gain = labels["gain"]
    report = asdict(model.report)
    renders_path = ctx.output / PILOT / "renders.json"
    renders = read_json(renders_path) if renders_path.is_file() else None
    reaches_r2 = bool(report["loo_r2"] >= selection.min_r2)
    return {
        "schema": SCHEMA,
        "source": ctx.config.source.name,
        "captions": len(order),
        "features": {"columns": len(table.names)},
        "pilot": {
            "size": len(rows),
            "seed": selection.pilot_seed,
            "labels": {
                "mean": float(gain.mean()),
                "std": float(gain.std()),
                "share_positive": float((gain > 0).mean()),
                "mean_fit_sd": float(labels["fit_sd"].mean()),
                "mean_fit_render": float(labels["fit_render"].mean()),
            },
            "renders": renders,
        },
        "model": report,
        "predicted_gain": {
            "mean": float(predicted.mean()),
            "std": float(predicted.std()),
            "mean_pilot": float(predicted[rows].mean()),
        },
        "gates": {
            "labels_finite": bool(np.isfinite(gain).all()),
            "loo_r2": report["loo_r2"],
            "min_r2": selection.min_r2,
            "loo_r2_reaches_min_r2": reaches_r2,
            "ranking_is_a_permutation": bool(np.array_equal(np.sort(order), np.arange(len(order)))),
            "pilot_inside_the_render_count_of_every_trained_arm": bool(
                len(rows) <= pilot_limit(ctx.config, len(order))
            ),
            "pilot_renders": render_gate(renders, len(rows)),
            # gate SEL of the plan: finite labels and the pilot's leave-one-out R2
            "sel_passes": bool(np.isfinite(gain).all() and reaches_r2),
        },
    }


def preflight(ctx: RunContext) -> None:
    """What the stage needs and what it was started with, checked before the invocation's receipt
    exists (a refused start leaves a finished stage's receipt ``complete``): stages 01 and 02, a
    pilot that fits the trained arms' render counts, and the identity of the directory, if it
    has one."""
    captions, pool = pool_tables(ctx)
    selection = ctx.config.selection
    limit = pilot_limit(ctx.config, len(captions))
    require(
        selection.pilot_size <= limit,
        f"The pilot ({selection.pilot_size} captions) is larger than the {limit} renders of the "
        f"smallest share among the arms [training] methods trains ({len(captions)} captions)",
        repair="Lower [selection] pilot_size or train only arms whose share holds the pilot",
    )
    check_identity(
        ctx.output,
        stage_identity(ctx, captions, pool.pixels_order_sha256(), source_min_score(ctx)),
        repair=REPAIR,
    )


def run(ctx: RunContext) -> dict:
    captions, pool = pool_tables(ctx)
    store = pool_features(ctx)
    min_score = source_min_score(ctx)
    settings = ctx.config.selection
    bind_identity(
        ctx.output,
        stage_identity(ctx, captions, pool.pixels_order_sha256(), min_score),
        repair=REPAIR,
    )
    with ctx.operation("pilot_rows"):
        rows = pilot_rows(ctx, len(captions))
    with ctx.operation("pilot_labels", pilot=len(rows)):
        labels = pilot_labels(ctx, rows, captions, store)
    with ctx.operation("features", captions=len(captions), min_score=min_score):
        table = feature_table(ctx, captions, store, settings, min_score)
    with ctx.operation("gain_model", pilot=len(rows)):
        model = gain_model(ctx, table, store, labels, settings)
    with ctx.operation("ranking", captions=len(captions)):
        predicted, order = caption_ranking(ctx, table, store, model, settings)
    summary = summarize(ctx, rows, labels, model, predicted, order, table)
    plot_selection(labels["gain"], predicted, order, figure_path(ctx.output))
    write_json(ctx.output / "data_dictionary.json", SELECTION_DICTIONARY)
    write_json(ctx.output / "summary.json", summary)
    return summary
