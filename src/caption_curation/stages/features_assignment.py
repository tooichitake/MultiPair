"""Stage 02: shared SynC front end, the reuse-penalized convex flow, the SynC baselines and the
data-side metrics of every assignment.

Outputs (``02_features_assignment/``):

- ``features/``                  pool feature store: siglip_text, siglip_image, sbert_text,
                                 clip_text, clip_patches, clip_global and the frozen CLIP head
- ``splits/<name>/<split>/``     CLIP features of the splits stage 01 prepared: the evaluated
                                 split of every benchmark and the own benchmark's validation split
- ``prefix/``                    Top-50 retrieval both ways, Top-15 candidates, round-trip scores
- ``tradeoff/``                  every solved weight (statistics, pairs), the knee selection, figure
- ``methods/<method>/pairs.npz`` pcmnet, sync, flow (+ summary.json per method)
- ``metrics/``                   data-side metrics of every method, including the exposure of its
                                 captions (``data_dictionary.json``)
- ``ties.json``                  how often captions tie on their best candidate, with the image use
                                 of the first-candidate argmax and of a random tie-break
                                 (descriptive)
- ``caption_best.npz``           every caption's best round-trip score

The retrieval prefix, the weight search and the flow at the selected weight are library code of
``assignment.weight_record``, ``assignment.masked_flow`` and ``retrieval.frontend`` (explicit
directories and arrays, any image pool); this module binds them to the run directory and writes
the baselines and the data-side metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..assignment.flow import independent_argmax
from ..assignment.knee import assignment_statistics
from ..assignment.masked_flow import MaskedFlow
from ..assignment.pair_scores import pairing_scores, tie_analysis
from ..assignment.weight_record import (
    knee_search,
    plot_arguments,
    problem_fingerprint,
    select_weight,
)
from ..benchmarks import benchmark_spec
from ..config import ModelsConfig
from ..context import RunContext
from ..data.feature_store import FeatureStore, write_pool_stores
from ..data.pairs import Pairs
from ..data.tables import CaptionTable, ImageTable
from ..encoders import cache as encoder_cache
from ..encoders import clip as clip_encoder
from ..encoders import sbert as sbert_encoder
from ..encoders import siglip as siglip_encoder
from ..metrics.reuse import reuse_statistics
from ..retrieval import frontend
from ..retrieval.sync import sync_selection
from ..utils import env
from ..utils.integrity import ordered_strings_sha256
from ..utils.io import read_json, save_npz, write_csv, write_json
from ..viz.curation import plot_bin_curves, plot_reuse, plot_weight_tradeoff
from . import layout
from .data_metrics import exposure_rows, pairing_references, write_pairing_quality
from .dictionaries import DATA_METRICS_DICTIONARY
from .layout import METRICS, pool_tables

# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------


@dataclass
class Tables:
    captions: CaptionTable
    images: ImageTable  # the pool: one image per caption, in caption order
    own_validation: ImageTable  # the source's own benchmark's validation split
    benchmarks: dict[str, ImageTable]  # the evaluated split of every benchmark of the profile


def load_tables(ctx: RunContext) -> Tables:
    captions, images = pool_tables(ctx)
    benchmarks = {
        name: ImageTable.load(layout.benchmark_dir(ctx, name, benchmark_spec(name).split))
        for name in ctx.config.evaluation.benchmarks
    }
    return Tables(captions, images, ImageTable.load(layout.own_validation_dir(ctx)), benchmarks)


def own_validation_store_dir(ctx: RunContext) -> Path:
    return layout.split_features_dir(ctx.output, ctx.config.own_benchmark, "validation")


# --------------------------------------------------------------------------------------------------
# Front end
# --------------------------------------------------------------------------------------------------


def encode_pool(ctx: RunContext, tables: Tables) -> dict[str, Path]:
    """Encode (or reuse cached encodings of) the captions, the pool and the primary validation.

    The pool and the primary validation split are encoded as one CLIP image bank, the layout of
    the reused bank, so the same cache is found again by its identity.
    """
    models, root, device = ctx.config.models, ctx.root, ctx.config.experiment.device
    texts = tables.captions.texts
    pool_paths = [str(ctx.path(path)) for path in tables.images.paths]
    text_digest = ordered_strings_sha256(texts)
    with ctx.operation("encode_siglip"):
        siglip = siglip_encoder.encode_siglip(
            texts,
            pool_paths,
            root=root,
            models=models,
            device=device,
            job=replace(
                encoder_cache.image_job(
                    "siglip", models, len(tables.images), tables.images.pixels_order_sha256()
                ),
                text_count=len(texts),
                text_order_sha256=text_digest,
            ),
        )
    with ctx.operation("encode_sbert"):
        sbert = sbert_encoder.encode_sbert(
            texts,
            root=root,
            models=models,
            device=device,
            job=encoder_cache.text_job("sbert_text", models, len(texts), text_digest),
        )
    with ctx.operation("encode_clip_text"):
        clip_text = clip_encoder.encode_clip_text(
            texts,
            root=root,
            models=models,
            device=device,
            job=encoder_cache.text_job("clip_text", models, len(texts), text_digest),
        )
    validation = tables.own_validation
    with ctx.operation("encode_clip_images"):
        clip = clip_encoder.encode_clip_images(
            pool_paths + [str(ctx.path(path)) for path in validation.paths],
            root=root,
            models=models,
            device=device,
            job=encoder_cache.image_job(
                "clip_images",
                models,
                len(tables.images) + len(validation),
                ordered_strings_sha256(tables.images.sha256 + validation.sha256),
            ),
        )
    return {**siglip, **sbert, **clip_text, **clip}


def write_evaluation_store(
    table: ImageTable, directory: Path, *, root: Path, models: ModelsConfig, device: str
) -> FeatureStore:
    """The CLIP patch and global features of one evaluation split, as the feature store of
    ``directory`` (the CLIP image cache serves a split that was encoded before)."""
    clip = clip_encoder.encode_clip_images(
        [str(env.resolve(root, path)) for path in table.paths],
        root=root,
        models=models,
        device=device,
        job=encoder_cache.image_job("clip_images", models, len(table), table.pixels_order_sha256()),
    )
    store = FeatureStore(directory)
    store.add("clip_patches", clip["clip_tokens"])
    store.add("clip_global", clip["clip_global"])
    store.save()
    return store


def write_feature_stores(ctx: RunContext, tables: Tables, encoded: dict[str, Path]) -> FeatureStore:
    """The pool store and the own validation store, then the store of every benchmark's evaluated
    split (encoded here from their own images; the CLIP image cache serves a split that was
    encoded before)."""
    store = write_pool_stores(
        {**encoded, "clip_patches": encoded["clip_tokens"]},
        pool_rows=len(tables.images),
        validation_rows=len(tables.own_validation),
        pool_directory=ctx.output / layout.FEATURES,
        validation_directory=own_validation_store_dir(ctx),
    )
    for name, table in tables.benchmarks.items():
        write_evaluation_store(
            table,
            layout.split_features_dir(ctx.output, name, benchmark_spec(name).split),
            root=ctx.root,
            models=ctx.config.models,
            device=ctx.config.experiment.device,
        )
    return store


def compute_frontend(ctx: RunContext, tables: Tables) -> None:
    """Encode (or reuse cached encodings) and run the exact retrieval and round-trip scoring."""
    encoded = encode_pool(ctx, tables)
    store = write_feature_stores(ctx, tables, encoded)
    with ctx.operation("retrieval_prefix"):
        frontend.retrieval_prefix(
            store["siglip_text"],
            store["siglip_image"],
            store["sbert_text"],
            ctx.output / layout.PREFIX,
            ctx.config.sync,
            device=ctx.config.experiment.device,
        )


# --------------------------------------------------------------------------------------------------
# Assignment
# --------------------------------------------------------------------------------------------------


def save_method(
    ctx: RunContext,
    name: str,
    pairs: Pairs,
    *,
    captions: int,
    images: int,
    best: np.ndarray,
    extra: dict | None = None,
) -> dict:
    """``methods/<name>/pairs.npz`` and ``summary.json`` (pair count, image reuse, pairing scores
    against each caption's best candidate, extras)."""
    pairs.validate(captions, images)
    directory = layout.method_dir(ctx.output, name)
    pairs.save(directory / "pairs.npz")
    summary = {
        "method": name,
        "pairs": len(pairs),
        "reuse": reuse_statistics(pairs.image_row, num_images=images).summary(),
        "pairing_scores": pairing_scores(pairs, best),
        **(extra or {}),
    }
    write_json(directory / "summary.json", summary)
    return summary


def baseline_methods(
    ctx: RunContext, candidates: np.ndarray, scores: np.ndarray, best: np.ndarray, image_count: int
) -> dict[str, dict]:
    """original (every caption with its own image) and sync (argmax, top keep_ratio); the argmax of
    every caption (the flow at w = 0) is described in ``ties.json``."""
    config = ctx.config
    n, m = len(candidates), image_count
    own = np.arange(n)
    hits = candidates == own[:, None]
    own_rank = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    own_score = np.where(own_rank >= 0, scores[own, np.maximum(own_rank, 0)], np.nan)
    counts = {"captions": n, "images": m, "best": best}
    summaries = {
        "pcmnet": save_method(
            ctx, "pcmnet", Pairs.from_assignment(own, own_rank, own_score), **counts
        )
    }
    selection = sync_selection(scores, config.sync.keep_ratio)
    argmax = independent_argmax(candidates, scores)
    summaries["sync"] = save_method(
        ctx,
        "sync",
        Pairs.from_assignment(
            argmax.image_rows, argmax.ranks, argmax.scores, keep=selection.kept_rows
        ),
        **counts,
        extra={"keep_ratio": config.sync.keep_ratio, "retained": len(selection.kept_rows)},
    )
    # SynC's argmax over every caption (the first maximum on ties, the flow at w = 0)
    first_candidate = assignment_statistics(
        argmax.image_rows, argmax.scores, best.astype(np.float64), m
    )
    write_json(
        ctx.output / "ties.json",
        tie_analysis(scores, candidates, best, m, config.experiment.seed, first_candidate),
    )
    return summaries


def assign(ctx: RunContext, tables: Tables) -> dict:
    """Every assignment of the candidate graph; ``caption_best.npz`` holds each caption's best
    round-trip score."""
    candidates, scores = frontend.candidate_graph(
        ctx.output / layout.PREFIX, ctx.config.sync.forward_k
    )
    best = scores.max(axis=1)
    save_npz(ctx.output / layout.CAPTION_BEST, best_score=best)
    image_count = len(tables.images)
    summaries = baseline_methods(ctx, candidates, scores, best, image_count)
    tradeoff = ctx.output / layout.TRADEOFF
    flow = MaskedFlow(candidates, scores, candidates >= 0, image_count, exit_cost=None)
    with ctx.operation("weight_search", rule="exact_knee"):
        points, weight, result = knee_search(
            flow,
            tradeoff,
            fingerprint=problem_fingerprint(candidates, scores, image_count),
        )
    select_weight(points, tradeoff)
    plot_weight_tradeoff(**plot_arguments(points), path=tradeoff / "tradeoff.png")
    statistics = next(point.statistics for point in points if point.weight == weight)
    summaries["flow"] = save_method(
        ctx,
        "flow",
        Pairs.from_assignment(result.image_rows, result.ranks, result.scores),
        captions=flow.captions,
        images=image_count,
        best=flow.best_scores,
        extra={"reuse_weight": weight, **statistics},
    )
    return {"reuse_weight": weight, "methods": summaries}


# --------------------------------------------------------------------------------------------------
# Data-side metrics of every method's pairs
# --------------------------------------------------------------------------------------------------


def _scalar_row(method: str, summary: dict) -> dict:
    row = {"method": method}
    for key, value in summary.items():
        if isinstance(value, dict):
            row.update({f"{key}_{name}": item for name, item in value.items()})
        elif isinstance(value, list):
            row.update({f"{key}_{index + 1}": item for index, item in enumerate(value)})
        else:
            row[key] = value
    return row


def data_metrics(ctx: RunContext, tables: Tables, methods: Sequence[str]) -> dict[str, dict]:
    """``metrics/``: ``pairing_quality`` of every method's pairs, tables and two figures."""
    output = ctx.output / METRICS
    image_count = len(tables.images)
    pairs = {
        method: Pairs.load(layout.method_dir(ctx.output, method) / "pairs.npz")
        for method in methods
    }
    write_pairing_quality(
        ctx,
        output,
        {
            method: (pairs[method].caption_row.astype(np.int64), pairs[method].image_row)
            for method in methods
        },
        lambda: pairing_references(ctx, tables.captions.texts),
        image_count=image_count,
        key_field="method",
        header={},
    )
    records = {method: read_json(output / f"{method}.json") for method in methods}
    write_csv(
        output / "methods.csv",
        [_scalar_row(method, record["summary"]) for method, record in records.items()],
    )
    write_csv(  # the kept captions by number of pictures, as stage 04 writes it for an arm
        output / "exposure.csv",
        [
            {"method": method, **row}
            for method in methods
            for row in exposure_rows(tables.captions.texts, pairs[method].caption_row)[1]
        ],
    )
    write_csv(
        output / "concept_coverage.csv",
        [
            {"method": method, **row}
            for method, record in records.items()
            for row in record["concept_coverage"]
        ],
    )
    write_json(output / "data_dictionary.json", DATA_METRICS_DICTIONARY)
    plot_reuse(
        {
            method: reuse_statistics(pairs[method].image_row, num_images=image_count)
            for method in methods
        },
        output / "reuse.png",
    )
    plot_bin_curves(
        {
            method: record["summary"]["retention_by_caption_rarity_bin"]
            for method, record in records.items()
        },
        output / "retention_by_rarity.png",
        ylabel="Share of captions kept",
        xlabel="Caption rarity quintile",
    )
    return {method: record["summary"] for method, record in records.items()}


# --------------------------------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------------------------------


def run(ctx: RunContext) -> dict:
    tables = load_tables(ctx)
    with ctx.operation("frontend"):
        compute_frontend(ctx, tables)
    with ctx.operation("assignment"):
        result = assign(ctx, tables)
    with ctx.operation("data_metrics"):
        result["data_metrics"] = data_metrics(ctx, tables, list(result["methods"]))
    write_json(ctx.output / "summary.json", result)
    return result
