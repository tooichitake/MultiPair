"""The pairing stage's checks of a finished arm: the data-side metrics of its pairs per scope, the
exposure of its captions, the render gain of its render set and gate P of the plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ..context import RunContext
from ..data.feature_store import FeatureStore, RowArray
from ..data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from ..metrics.pair_quality import PairingReferences
from ..metrics.reuse import reuse_statistics
from ..selection.pilot import gain_labels
from ..utils.integrity import require
from ..utils.io import load_npz, save_npz, write_csv
from ..viz.curation import plot_reuse
from . import layout
from .data_metrics import exposure_rows, pairing_references, write_pairing_quality
from .layout import METRICS
from .pairing_inputs import Inputs
from .renders import render_bank

GAIN_BLOCK_ROWS = 65_536  # captions per block of the render gain: [block, d] vectors held at a time


def metric_scopes(pairs: Pairs) -> dict[str, np.ndarray]:
    """Pair masks of the scopes the metrics are written for: all pairs, the render pairs, and
    where the pairs have roles, the own and the other pictures."""
    scopes = {"all": np.ones(len(pairs), dtype=bool), "render": pairs.origin == 1}
    if pairs.role is not None:
        scopes.update(own=pairs.role == ROLE_OWN, other=pairs.role == ROLE_OTHER)
    return {name: mask for name, mask in scopes.items() if mask.any()}


def data_metrics(
    ctx: RunContext, inputs: Inputs, pairs: Pairs, image_count: int
) -> dict[str, dict]:
    """``metrics/<scope>.json``: ``pairing_quality`` of the arm's pairs per scope, and the reuse
    figure. The image features are the pool's CLIP globals followed by the renders'."""
    output = ctx.output / METRICS
    scopes = metric_scopes(pairs)

    def references() -> PairingReferences:
        shared = pairing_references(ctx, inputs.captions.texts, inputs.stage02)
        renders = FeatureStore.open(ctx.output / layout.FEATURES)
        features = shared.image_features
        if "clip_global" in renders.index["arrays"]:
            features = RowArray.concat([features, renders["clip_global"]])
        return replace(shared, image_features=features)

    summaries = write_pairing_quality(
        ctx,
        output,
        {
            scope: (pairs.caption_row[mask].astype(np.int64), pairs.image_row[mask])
            for scope, mask in scopes.items()
        },
        references,
        image_count=image_count,
        key_field="scope",
        header={"method": ctx.method},
    )
    plot_reuse(
        {
            scope: reuse_statistics(pairs.image_row[mask], num_images=image_count)
            for scope, mask in scopes.items()
        },
        output / "reuse.png",
    )
    return summaries


def exposure(ctx: RunContext, inputs: Inputs, pairs: Pairs) -> dict:
    """``metrics/exposure.csv`` and the summary's ``exposure``: the kept captions grouped by the
    number of pictures they have (captions, training samples, long captions;
    ``data_metrics.exposure_rows``)."""
    min_words, rows = exposure_rows(inputs.captions.texts, pairs.caption_row)
    write_csv(ctx.output / METRICS / "exposure.csv", rows)
    return {
        "kept_captions": sum(row["captions"] for row in rows),
        "samples": len(pairs),
        "long_caption_min_words": min_words,
        "by_pictures_per_caption": rows,
    }


def render_gain(
    ctx: RunContext,
    store: FeatureStore,
    rows: np.ndarray,
    *,
    groups: Mapping[str, int] | None = None,
) -> dict | None:
    """``metrics/render_gain.npz`` and its summary: for every caption of the render set, the SigLIP2
    cosine to its pool picture (``fit_sd``), to its render (``fit_render``) and their difference
    (``gain``: the label of the stage-03 pilot, here over the whole set). None for an arm without
    renders. ``groups`` are the row counts of a priority set in set order; the summary then also
    holds the same six numbers for each group (``"groups"``, else None). The pilot group is a
    uniform sample of the captions; the other groups are selected."""
    if len(rows) == 0:
        return None
    path = ctx.output / METRICS / "render_gain.npz"
    if path.is_file():
        columns = load_npz(path)
    else:
        renders = FeatureStore.open(ctx.output / layout.FEATURES)["siglip_image"]
        parts: list[list[np.ndarray]] = [[], [], []]  # fit_sd, fit_render, gain per block
        for start in range(0, len(rows), GAIN_BLOCK_ROWS):
            block = rows[start : start + GAIN_BLOCK_ROWS]
            labels = gain_labels(  # each [block, d]
                store["siglip_text"].take(block),
                store["siglip_image"].take(block),
                renders.take(np.arange(start, start + len(block))),
            )
            for part, column in zip(
                parts, (labels.fit_sd, labels.fit_render, labels.gain), strict=True
            ):
                part.append(column)
        fit_sd, fit_render, gain = (np.concatenate(part).astype(np.float32) for part in parts)
        save_npz(
            path,
            caption_row=rows.astype(np.int64),
            fit_sd=fit_sd,
            fit_render=fit_render,
            gain=gain,
        )
        columns = load_npz(path)
    fit_sd, fit_render, gain = (
        columns[name].astype(np.float64) for name in ("fit_sd", "fit_render", "gain")
    )
    summary = gain_summary(fit_sd, fit_render, gain)
    summary["groups"] = None
    if groups is not None:
        require(
            sum(groups.values()) == len(rows),
            f"The render gain groups hold {sum(groups.values())} captions, the render set "
            f"{len(rows)}",
            repair="Pass the group sizes of the set's record",
        )
        ends = np.cumsum(list(groups.values()))
        slices = zip(groups, ends - np.array(list(groups.values())), ends, strict=True)
        summary["groups"] = {
            name: gain_summary(fit_sd[a:b], fit_render[a:b], gain[a:b]) for name, a, b in slices
        }
    return summary


def gain_summary(fit_sd: np.ndarray, fit_render: np.ndarray, gain: np.ndarray) -> dict:
    """The six numbers of the render gain over the captions given (float64 vectors ``[n]``)."""
    return {
        "captions": len(gain),
        "mean_fit_sd": float(fit_sd.mean()) if len(gain) else None,
        "mean_fit_render": float(fit_render.mean()) if len(gain) else None,
        "mean_gain": float(gain.mean()) if len(gain) else None,
        "median_gain": float(np.median(gain)) if len(gain) else None,
        "share_gain_positive": float((gain > 0).mean()) if len(gain) else None,
    }


def pairing_gates(
    ctx: RunContext, pairing: dict, pairs: Pairs, rows: np.ndarray, renderer: str
) -> dict:
    """Gate P of the plan (section 6), computed from the finished pairs: the invariants, the pair
    count against the kept captions and their pictures, the share of captions that left the first
    flow, the reuse weight and reuse statistics, the own-picture and render shares and the renders
    the bank lacks (0)."""
    counts, invariants = pairing["summary"], pairing["invariants"]
    kept = counts["kept_pairs"]
    constructed = counts["own_pairs"] + counts["other_pairs"] if pairs.role is not None else kept
    missing = int((~render_bank(ctx, renderer).covered(rows)).sum()) if len(rows) else 0
    gates = {
        "invariants_checked": len(invariants),
        "invariants_failed": sum(not passed for passed in invariants.values()),
        "kept_captions": kept,
        "captions_with_pairs": counts["captions_with_pairs"],
        "pairs": counts["pairs"],
        "pairs_per_kept_caption": counts["pairs"] / kept,
        "pairs_as_constructed": constructed,
        "exit_share": counts["first_flow_left"] / counts["captions"],
        "reuse_weight": counts["reuse_weight"],
        "reuse_weight_searched": counts["reuse_weight_searched"],
        "effective_images": counts["effective_images"],
        "max_reuse": counts["max_reuse"],
        "own_pair_share": counts.get("own_pair_share"),
        "render_pair_share": counts["render_share"],
        "bank_missing": missing,
    }
    gates["passes"] = bool(
        gates["invariants_failed"] == 0
        and gates["captions_with_pairs"] == kept  # exactly the kept captions have pairs
        and gates["pairs"] == constructed
        and missing == 0
    )
    return gates
