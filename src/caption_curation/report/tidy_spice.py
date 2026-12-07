"""The SPICE parts of every reading: the mean over the test images of the per-image precision,
recall and F of each SPICE category.

The per-image tuples of stage 06 (``scores/per_image.npz``: ``spice_<Category>_pr``, ``_re`` and
``_f``) hold a NaN for an image with no tuple of the category; the mean skips those images, which
is how the official score aggregates (the ``All`` F of a reading is its SPICE, and the table checks
it). Values are in points (x100); the ``mean`` row of a fit's seeds is the mean of the per-seed
values.
"""

from __future__ import annotations

import warnings
from statistics import fmean

import numpy as np

from .errors import BadInputError
from .outputs import BuildContext, Built, Row

CATEGORIES = ("All", "Object", "Attribute", "Relation", "Color", "Cardinality", "Size")
PARTS = (("precision", "pr"), ("recall", "re"), ("f", "f"))
POINTS = 100.0
TOLERANCE = 1e-6  # the largest gap, native scale, between the All F and the SPICE of the reading


def _mean(values: np.ndarray) -> float | None:
    """The mean over the images that have tuples; ``None`` when no image has any."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the mean of an all-NaN array
        found = np.nanmean(np.asarray(values, dtype=np.float64))
    return None if np.isnan(found) else float(POINTS * found)


def _seed_means(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, float | None]]:
    return {
        category: {part: _mean(arrays[f"spice_{category}_{suffix}"]) for part, suffix in PARTS}
        for category in CATEGORIES
    }


def _reading(ctx: BuildContext, profile: str, entry, arm: str, benchmark: str, seed: int) -> float:
    """The SPICE of a fit's reading in ``results_long`` (native scale)."""
    found = [
        row["value"]
        for row in ctx.tables["results_long"]
        if (row["profile"], row["captioner"], row["arm"], row["domain"], row["seed"], row["metric"])
        == (profile, entry.captioner, arm, benchmark, seed, "SPICE")
    ]
    if len(found) != 1:
        raise BadInputError("results_long", f"{len(found)} SPICE readings of {arm}/{benchmark}")
    return found[0]


def spice_parts(ctx: BuildContext) -> Built:
    """One row per fit, test set, seed (or ``mean``) and SPICE category."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            for benchmark in entry.benchmarks:
                per_seed: dict[int, dict[str, dict[str, float | None]]] = {}
                for seed in entry.seeds:
                    arrays = ctx.records.get(
                        profile,
                        "per_image",
                        captioner=entry.captioner,
                        arm=arm,
                        seed=seed,
                        domain=benchmark,
                    )
                    per_seed[seed] = _seed_means(arrays)
                    reading = _reading(ctx, profile.source, entry, arm, benchmark, seed)
                    found = per_seed[seed]["All"]["f"]
                    if found is None or abs(found / POINTS - reading) > TOLERANCE:
                        raise BadInputError(
                            f"{profile.source}/06_evaluation/{entry.captioner}/{arm}/seed_{seed}/"
                            f"{benchmark}/scores/per_image.npz",
                            f"the mean All F of the per-image SPICE is {found}, the reading of "
                            f"the fit has SPICE {reading}",
                            repair="Run stage 06 of the arm again",
                        )
                key = {
                    "profile": profile.source,
                    "captioner": entry.captioner,
                    "arm": arm,
                    "benchmark": benchmark,
                }
                for category in CATEGORIES:
                    for seed, found in per_seed.items():
                        rows.append(key | {"seed": seed, "category": category, **found[category]})
                    rows.append(
                        key
                        | {"seed": "mean", "category": category}
                        | _mean_over_seeds([found[category] for found in per_seed.values()])
                    )
    return Built({"spice_parts": rows})


def _mean_over_seeds(parts: list[dict[str, float | None]]) -> dict[str, float | None]:
    return {
        name: None
        if any(part[name] is None for part in parts)
        else fmean(part[name] for part in parts)
        for name, _ in PARTS
    }
