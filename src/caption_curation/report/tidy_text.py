"""The tables of the generated captions: their diversity, the objects they mention and the CIDEr
difference between the main arm and SynC by groups of test images.

The values are the extended metrics and per-image scores of stage 06 at the chosen windows; the
report only lines the seeds up, averages them and counts. The groups of ``image_groups`` are the
reference length (terciles of ``reference_mean_words``, stage 01) and the rarity bin of the
reference words (stage 06), both defined by the references and so independent of any method.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..benchmarks import benchmark_spec
from .errors import BadInputError
from .outputs import BuildContext, Built, Row, mean
from .paper_layout import MAIN, SYNC
from .study import CaptionerEntry, Profile

# The arm the paper compares the main arm with by image group (SynC).
# Reference length groups: the images ranked by ``reference_mean_words`` (a stable rank over the
# order of the benchmark's ``images.jsonl``, so ties keep that order) and cut in this many groups of
# equal size: group = min(rank * 3 // n, 2).
LENGTH_GROUPS = 3
# Two per-image CIDEr values are equal when they differ by less than this (the scores are float64
# sums, so identical captions give identical values and this only absorbs rounding).
EQUAL_TOLERANCE = 1e-9
DIVERSITY_FIELDS = (
    "captions",
    "vocabulary_used",
    "mean_length",
    "unique_caption_share",
    "distinct_1",
    "distinct_2",
    "copied_training_caption_share",
    "novel_caption_share",
    "rare_word_tokens_share",
)
CHAIR_FIELDS = (
    "chair_i",
    "chair_s",
    "object_mentions_per_caption",
    "object_recall_micro",
    "object_recall_macro",
)


def _seed_means(rows: list[Row], keys: tuple[str, ...]) -> Row:
    """The mean over ``rows`` (one per seed) of every key; None where a seed has None."""
    return {
        key: None if any(row[key] is None for row in rows) else mean([row[key] for row in rows])
        for key in keys
    }


def _extended(ctx: BuildContext, profile: Profile, entry: CaptionerEntry, arm: str):
    for benchmark in entry.benchmarks:
        for seed in entry.seeds:
            yield (
                benchmark,
                seed,
                ctx.records.get(
                    profile,
                    "extended",
                    captioner=entry.captioner,
                    arm=arm,
                    seed=seed,
                    domain=benchmark,
                ),
            )


def diversity(ctx: BuildContext) -> Built:
    """``extended.json [diversity]`` of every arm, benchmark and seed, and the mean over seeds."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            per_fit: dict[str, list[Row]] = {}
            for benchmark, seed, record in _extended(ctx, profile, entry, arm):
                values = {key: record["diversity"][key] for key in DIVERSITY_FIELDS}
                per_fit.setdefault(benchmark, []).append(values)
                rows.append(_key(profile, entry, arm, benchmark, seed) | values)
            for benchmark, listed in per_fit.items():
                rows.append(
                    _key(profile, entry, arm, benchmark, "mean")
                    | _seed_means(listed, DIVERSITY_FIELDS)
                )
    return Built({"diversity": rows})


def _key(profile: Profile, entry: CaptionerEntry, arm: str, benchmark: str, seed: Any) -> Row:
    return {
        "profile": profile.source,
        "captioner": entry.captioner,
        "arm": arm,
        "benchmark": benchmark,
        "seed": seed,
    }


def objects(ctx: BuildContext) -> Built:
    """``extended.json [chair]``: the object recall and hallucination of every arm, benchmark and
    seed (band ``all``) and the recall by category-frequency band (bands 0, rarest, to 3), with the
    mean over seeds. The band's instances are the same in every fit of a benchmark."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            collected: dict[tuple[str, Any], list[Row]] = {}
            for benchmark, seed, record in _extended(ctx, profile, entry, arm):
                chair = record["chair"]
                key = _key(profile, entry, arm, benchmark, seed)
                overall = {name: chair[name] for name in CHAIR_FIELDS}
                collected.setdefault((benchmark, "all"), []).append(overall)
                rows.append(key | {"band": "all"} | overall)
                for band in chair["recall_by_band"]:
                    values = _band(band)
                    collected.setdefault((benchmark, band["band"]), []).append(values)
                    rows.append(key | {"band": band["band"]} | values)
            for (benchmark, band), listed in collected.items():
                rows.append(
                    _key(profile, entry, arm, benchmark, "mean")
                    | {"band": band}
                    | _band_mean(listed, profile, arm, benchmark)
                )
    return Built({"objects": rows})


def _band(band: dict) -> Row:
    return {
        "lower": band["lower"],
        "upper": band["upper"],
        "categories": len(band["categories"]),
        "instances": band["instances"],
        "hits": band["hits"],
        "recall": band["recall"],
    }


def _band_mean(listed: list[Row], profile: Profile, arm: str, benchmark: str) -> Row:
    if "instances" not in listed[0]:
        return _seed_means(listed, CHAIR_FIELDS)
    if len({row["instances"] for row in listed}) != 1:
        raise BadInputError(
            f"{profile.source}/{arm}/{benchmark} extended.json",
            "the seeds of a fit hold different numbers of annotated objects in a band",
            repair="Run stage 06 of the arm again: the objects of a benchmark do not depend on "
            "the seed",
        )
    first = listed[0]
    keys = ("hits", "recall")
    return {
        "lower": first["lower"],
        "upper": first["upper"],
        "categories": first["categories"],
        "instances": first["instances"],
        **_seed_means(listed, keys),
    }


# ---- image groups ------------------------------------------------------------------------------


def length_groups(lengths: np.ndarray) -> np.ndarray:
    """The reference-length group of every image (0 shortest): a stable rank over the order of
    ``lengths`` cut in ``LENGTH_GROUPS`` equal parts."""
    count = len(lengths)
    rank = np.empty(count, dtype=np.int64)
    rank[np.argsort(lengths, kind="stable")] = np.arange(count)
    return np.minimum(rank * LENGTH_GROUPS // count, LENGTH_GROUPS - 1)


def _group_row(
    key: Row, grouping: str, group: Any, difference: np.ndarray, mask: np.ndarray
) -> Row:
    values = difference[mask]
    return key | {
        "grouping": grouping,
        "group": group,
        "images": int(mask.sum()),
        "mean_difference": float(values.mean()),
        "share_higher": float((values > EQUAL_TOLERANCE).mean()),
        "share_equal": float((np.abs(values) <= EQUAL_TOLERANCE).mean()),
        "share_lower": float((values < -EQUAL_TOLERANCE).mean()),
        "median_difference": float(np.median(values)),
    }


def _mean_cider(
    ctx: BuildContext, profile: Profile, entry: CaptionerEntry, arm: str, benchmark: str
) -> tuple[list[str], np.ndarray]:
    """The image ids and the per-image CIDEr of an arm at its chosen windows, averaged over the
    seeds (every seed scores the same images in the same order)."""
    arrays, ids = [], None
    for seed in entry.seeds:
        fields = {"captioner": entry.captioner, "arm": arm, "seed": seed, "domain": benchmark}
        found = ctx.records.get(profile, "corpus", **fields)["image_ids"]
        if ids is not None and found != ids:
            raise BadInputError(
                f"{profile.source}/{arm}/{benchmark} corpus.json",
                "the seeds of a fit were scored on different images",
                repair="Run stage 06 of the arm again",
            )
        ids = found
        arrays.append(ctx.records.get(profile, "per_image", **fields)["CIDEr"])
    return ids, np.mean(arrays, axis=0)


def image_groups(ctx: BuildContext) -> Built:
    """The CIDEr of the main arm minus the control's, per image averaged over the seeds, over all
    images and by reference-length tercile and rarity bin of every benchmark."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        if MAIN not in entry.arms or SYNC not in entry.arms:
            continue
        for benchmark in entry.benchmarks:
            ids, subject = _mean_cider(ctx, profile, entry, MAIN, benchmark)
            control_ids, control = _mean_cider(ctx, profile, entry, SYNC, benchmark)
            if ids != control_ids:
                raise BadInputError(
                    f"{profile.source}/{benchmark}",
                    "the main arm and the control were scored on different images",
                    repair="Run stage 06 of both arms again",
                )
            difference = subject - control
            key = {
                "profile": profile.source,
                "captioner": entry.captioner,
                "benchmark": benchmark,
                "arm": MAIN,
                "control": SYNC,
            }
            everything = np.ones(len(ids), dtype=bool)
            rows.append(_group_row(key, "all", "all", difference, everything))
            for group, mask in _groups(_length_labels(ctx, profile, benchmark, ids)):
                rows.append(_group_row(key, "length", group, difference, mask))
            if entry.extended_metrics:
                bins = ctx.records.get(
                    profile,
                    "extended_per_image",
                    captioner=entry.captioner,
                    arm=MAIN,
                    seed=entry.seeds[0],
                    domain=benchmark,
                )["rarity_cider__rarity_bin"]
                for group, mask in _groups(np.asarray(bins)):
                    rows.append(_group_row(key, "rarity", group, difference, mask))
    return Built({"image_groups": rows})


def _groups(labels: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(group number from 1, mask) of every group present, shortest or commonest first."""
    return [(int(label) + 1, labels == label) for label in np.unique(labels)]


def _length_labels(
    ctx: BuildContext, profile: Profile, benchmark: str, ids: list[str]
) -> np.ndarray:
    """The reference-length group of the images ``ids`` (stage 01's ``reference_mean_words``): the
    rank is taken over the benchmark's whole ``images.jsonl``, in its order, so ties keep it."""
    spec = benchmark_spec(benchmark)
    table = ctx.records.get(profile, "benchmark_images", dataset=benchmark, split=spec.split)
    groups = length_groups(np.asarray([row["reference_mean_words"] for row in table]))
    by_image = {row["image_id"]: int(group) for row, group in zip(table, groups, strict=True)}
    missing = [image for image in ids if image not in by_image]
    if missing:
        raise BadInputError(
            f"{profile.source}/01_prepare/benchmarks/{benchmark}/{spec.split}/images.jsonl",
            f"has no row for the scored images {missing[:3]}",
            repair="Run stage 01 (prepare) again",
        )
    return np.asarray([by_image[image] for image in ids])
