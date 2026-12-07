"""The tables of the training data: the images of every benchmark, the statistics of the pairs of
every arm (with the mean round-trip score of its pairs, the distinct images per kept caption and
the share of the training samples that belong to long captions), the use of every picture and the
exposure of the captions.

They are the data-side records of stages 01, 02 and 04 (the benchmarks' summary, the baselines'
metrics, the arms' ``summary.json``, ``metrics/`` and ``pairs.npz``) read per profile and arm. The
selection of the renders is ``tidy_selection``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..benchmarks import benchmark_spec
from ..registry import method_spec
from .errors import BadInputError
from .numbers import long_sample_share
from .outputs import BuildContext, Built, Row
from .read import command
from .study import Profile


def _recipe(arm: str):
    return method_spec(arm).pairing


def benchmarks(ctx: BuildContext) -> Built:
    """The images of every benchmark's evaluated split (and of the subsets of NoCaps) as stage 01
    prepared them."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        recorded = ctx.records.get(profile, "prepare_summary")["benchmarks"]
        for name in profile.captioners[0].benchmarks:
            spec = benchmark_spec(name)
            split = recorded[name][spec.split]
            counts = split.get("subset_counts") or {}
            rows.append(
                {
                    "profile": profile.source,
                    "benchmark": name,
                    "split": spec.split,
                    "images": split["image_count"],
                    **{f"images_{subset}": counts.get(subset) for subset in spec.subsets},
                }
            )
    return Built({"benchmarks": rows})


PAIR_COLUMNS = (
    "profile",
    "arm",
    "pairs",
    "kept_captions",
    "pairs_per_caption",
    "images_per_caption",
    "long_sample_share",
    "unique_images",
    "pool_images",
    "pool_used_share",
    "effective_images",
    "max_reuse",
    "used_once_share",
    "mean_score",
    "render_pair_share",
    "own_pairs",
    "other_pairs",
    "reuse_weight",
    "cut_score",
    "min_score",
    "exit_share",
    "other_pictures_per_caption",
)


def pairs(ctx: BuildContext) -> Built:
    """The statistics of the training pairs of every arm of every profile."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        for arm in profile.arms():
            if _recipe(arm) is None:
                summary = ctx.records.get(profile, "baseline_metrics", method=arm)["summary"]
                columns = ctx.records.get(profile, "baseline_pairs", method=arm)
                kept = int(np.unique(columns["caption_row"]).size)
                listed = len(columns["caption_row"])
                values = _statistics(summary) | {
                    "kept_captions": kept,
                    "render_pair_share": 0.0,
                    "pairs_per_caption": listed / kept,
                    "images_per_caption": listed / kept,  # the pairs of a caption are distinct
                    "mean_score": _mean_score(columns),
                }
            else:
                record = ctx.records.get(profile, "pairing_summary", arm=arm)
                identity = ctx.records.get(profile, "pairing_identity", arm=arm)
                values = _arm_values(record) | {
                    "other_pictures_per_caption": identity["other_pictures_per_caption"],
                    "mean_score": _mean_score(ctx.records.get(profile, "pairing_pairs", arm=arm)),
                }
            _require_trained_on(ctx, profile, arm, values["pairs"])
            values["long_sample_share"] = _long_sample_share(_exposure_rows(ctx, profile, arm))
            found = {"profile": profile.source, "arm": arm} | values
            rows.append({column: found.get(column) for column in PAIR_COLUMNS})
    return Built({"pairs": rows})


def _mean_score(columns: dict[str, np.ndarray]) -> float | None:
    """The mean round-trip score of the pairs (``score`` of ``pairs.npz``), or None when some pair
    has none (a NaN: the source's own pairs carry no round-trip score)."""
    score = np.asarray(columns["score"], dtype=np.float64)
    return float(score.mean()) if np.isfinite(score).all() else None


def _require_trained_on(ctx: BuildContext, profile: Profile, arm: str, pairs: int) -> None:
    """Every fit of the arm (every captioner and seed) trained on the pairs the arm's pair record
    holds now: as many, and the same ones in every seed (``job.json`` identity). A stage 02 or 04
    run again after the fits would leave records of pairs the fits never saw."""
    stage = "pairing" if _recipe(arm) is not None else "features_assignment"
    for entry in profile.captioners:
        if arm not in entry.arms:
            continue
        digests = set()
        for seed in entry.seeds:
            job = ctx.records.get(profile, "job", captioner=entry.captioner, arm=arm, seed=seed)
            digests.add(job["identity"]["pairs"])
            if job["pairs"] != pairs:
                raise BadInputError(
                    f"{profile.source}/05_training/{entry.captioner}/{arm}/seed_{seed}/job.json",
                    f"the fit trained on {job['pairs']} pairs, the pair record of stage {stage} "
                    f"holds {pairs}: the stage was run again after the fit",
                    repair=f"Train and read the arm again over the pairs it holds now, or restore "
                    f"them ({command(entry.profile, stage, arm)} made them)",
                )
        if len(digests) != 1:
            raise BadInputError(
                f"{profile.source}/05_training/{entry.captioner}/{arm}",
                f"the seeds trained on {len(digests)} different sets of pairs: the stage {stage} "
                "was run between two of them",
                repair="Train the arm again over one set of pairs "
                f"({command(entry.profile, stage, arm)})",
            )


def _statistics(summary: dict[str, Any]) -> Row:
    return {
        "pairs": summary["pairs"],
        "unique_images": summary["unique_images"],
        "pool_images": summary["pool_images"],
        "pool_used_share": summary["unique_images"] / summary["pool_images"],
        "effective_images": summary["effective_images"],
        "max_reuse": summary["max_reuse"],
        "used_once_share": summary["images_used_once_share"],
    }


def _arm_values(record: dict[str, Any]) -> Row:
    pairing, gates = record["pairing"], record["gates"]
    kept = pairing["captions_with_pairs"]
    return _statistics(record["data_metrics"]["all"]) | {
        "kept_captions": kept,
        "render_pair_share": gates["render_pair_share"],
        "own_pairs": pairing.get("own_pairs"),
        "other_pairs": pairing.get("other_pairs"),
        "pairs_per_caption": pairing["pairs"] / kept,
        "images_per_caption": _images_per_caption(pairing["pictures_per_caption"]),
        "reuse_weight": pairing["reuse_weight"],
        "cut_score": pairing["cut_score"],
        "min_score": pairing["min_score"],
        "exit_share": gates["exit_share"],
    }


def _images_per_caption(histogram: dict[str, int]) -> float:
    """The distinct images of a kept caption on average, from the stage's count of captions by
    number of distinct images (it differs from the pairs per caption only for an arm whose pairs
    repeat a picture)."""
    return sum(int(images) * count for images, count in histogram.items()) / sum(histogram.values())


def _exposure_rows(ctx: BuildContext, profile: Profile, arm: str) -> list[dict[str, Any]]:
    """The rows of ``exposure.csv`` of an arm (stage 02 for the source's own pairs and SynC, stage
    04 for the others), without the column that names the arm."""
    if _recipe(arm) is None:
        return [
            row for row in ctx.records.get(profile, "baseline_exposure") if row["method"] == arm
        ]
    return ctx.records.get(profile, "pairing_exposure", arm=arm)


def _long_sample_share(rows: list[dict[str, Any]]) -> float | None:
    """The share of the training samples that belong to long captions (``None`` for pairs whose
    exposure records no long captions: the source's own pairs)."""
    if any(row["long_captions"] is None for row in rows):
        return None
    return long_sample_share(rows)


def image_use(ctx: BuildContext) -> Built:
    """How many pictures are used exactly k times and how many pairs sit on pictures used at least
    k times, from the reuse histogram of every arm (k = 0 is the unused pictures)."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        for arm in profile.arms():
            if _recipe(arm) is None:
                histogram = ctx.records.get(profile, "baseline_arrays", method=arm)
            else:
                histogram = ctx.records.get(profile, "pairing_arrays", arm=arm)
            images = np.asarray(histogram["reuse_histogram"], dtype=np.int64)
            uses = np.arange(len(images))
            on_picture = images * uses  # pairs on the pictures used exactly k times
            at_least = np.cumsum(on_picture[::-1])[::-1]  # pairs on pictures used >= k times
            for k in uses:
                rows.append(
                    {
                        "profile": profile.source,
                        "arm": arm,
                        "uses_k": int(k),
                        "images": int(images[k]),
                        "pairs_at_least_k": int(at_least[k]),
                        "share_of_pairs_at_least_k": float(at_least[k] / at_least[0]),
                    }
                )
    return Built({"image_use": rows})


def exposure(ctx: BuildContext) -> Built:
    """How many pictures the kept captions have, and how often training sees them (rows of
    ``exposure.csv`` of stages 02 and 04)."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        for arm in profile.arms():
            listed = _exposure_rows(ctx, profile, arm)
            rows += [
                {"profile": profile.source, "arm": arm}
                | {key: value for key, value in row.items() if key != "method"}
                for row in listed
            ]
    return Built({"exposure": rows})
