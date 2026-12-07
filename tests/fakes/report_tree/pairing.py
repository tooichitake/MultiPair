"""Stage 04 of the synthetic run tree: the summary, identity, metrics and front end of an arm, the
gain of its renders and, for the arm that renders every caption, the selection analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caption_curation.registry import method_spec
from caption_curation.selection.analysis import ANALYSIS_SEED, DRAWS, ORDERINGS
from caption_curation.stages import layout
from fakes import report_paths as paths
from fakes.report_records import (
    CAPTIONS,
    PILOT,
    bank_directory,
    invocation_log,
    level,
    savez,
    stats,
    write_csv,
    write_json,
)

from .source import ensure, exposure_rows


def write_pairing(run: Path, arm: str, source: str) -> None:
    """The summary, identity, data metrics, exposure and front end of an arm that pairs."""
    directory = paths.arm_directory(run, "pairing", arm)
    made = stats(arm, source)
    histogram = made.pop("histogram")
    recipe = method_spec(arm).pairing
    kept = 400
    pairs = made["pairs"]
    priority = recipe.selection.selector == "priority"
    repeated = method_spec(arm).repeats_pairs
    gain = None
    if recipe.renders:
        gain = render_gain(
            {"pilot": 100, "poor_match": 150, "long_captions": 200} if priority else {},
            int(recipe.selection.share * CAPTIONS),
            arm,
        )
    summary = {
        "recipe": {
            "share": recipe.selection.share,
            "renderer": recipe.renderer,
            "bank_directory": bank_directory(source, recipe.renderer) if recipe.renders else None,
        },
        "pool": {
            "sd_pictures": CAPTIONS,
            "renders": int((recipe.selection.share or 0) * CAPTIONS),
        }
        | (
            {
                "priority": {
                    "pilot": 100,
                    "poor_match": 150,
                    "long_captions": 150,
                    "order_sha256": "o" * 64,
                    "long_caption_min_words": 11,
                }
            }
            if priority
            else {}
        ),
        "renders": {"renders": 1, "ensure": ensure(0) if recipe.renders else None},
        "pairing": {
            "captions_with_pairs": kept,
            "pairs": pairs,
            "pictures_per_caption": pictures_per_caption(kept, pairs, repeated),
            "own_pairs": pairs // 3,
            "other_pairs": pairs - pairs // 3,
            "reuse_weight": 0.036,
            "cut_score": 0.78,
            "min_score": 0.754,
        },
        "gates": {"render_pair_share": 0.3 if recipe.renders else 0.0, "exit_share": 0.06},
        "render_gain": gain,
        "data_metrics": {"all": made},
    }
    write_json(directory / "summary.json", summary)
    write_json(
        directory / layout.IDENTITY,
        {"render_rows_sha256": "r" * 64, "other_pictures_per_caption": 3},
    )
    savez(directory / layout.METRICS / "all.npz", reuse_histogram=histogram)
    write_csv(directory / layout.METRICS / "exposure.csv", exposure_rows((1, 2, 3, 4, 5)))
    front = (
        {"source": "stage 02 prefix"}
        if not recipe.renders
        else {"source": "union front end", "key": "k" * 16, "elapsed_seconds": 300.0}
    )
    write_json(directory / "front_end.json", front)
    invocation_log(directory)
    if recipe.selection.renders_every_caption:
        write_analysis(directory)


def pictures_per_caption(kept: int, pairs: int, repeated: bool) -> dict[str, int]:
    """The captions by number of distinct pictures: the pairs spread over the kept captions as
    evenly as they go (one picture each when the arm repeats the pair of a caption)."""
    if repeated:
        return {"1": kept}
    each, extra = divmod(pairs, kept)
    return {str(each): kept - extra, **({str(each + 1): extra} if extra else {})}


def render_gain(groups: dict[str, int], renders: int, arm: str) -> dict:
    """The gain of the renders of an arm: all of them and, for a priority selection, each group."""

    def block(captions: int, name: str) -> dict:
        return {
            "captions": captions,
            "mean_fit_sd": 0.172,
            "mean_fit_render": 0.165,
            "mean_gain": 0.006 + level(arm, name) / 100,
            "median_gain": 0.004,
            "share_gain_positive": 0.57,
        }

    gain = block(renders, "all")
    gain["groups"] = {name: block(count, name) for name, count in groups.items()} or None
    return gain


def write_analysis(directory: Path) -> None:
    """The selection analysis of the arm that renders every caption."""
    metrics = directory / layout.METRICS
    orderings = {
        name: {
            "captions": 400,
            "captured_pct": 50.0 + index,
            "mean_gain": 0.005 + 0.001 * index,
            "share_positive": 0.55 + 0.01 * index,
            "overlap_with_repair": 0.5,
        }
        for index, name in enumerate(ORDERINGS)
    }
    for name in ("predicted", "rank_sum", "lowest_sd_fit", "longest"):
        orderings[name]["spearman_out_of_pilot"] = 0.4 + 0.1 * ORDERINGS.index(name)
    record = {
        "captions": CAPTIONS,
        "pilot_captions": PILOT,
        "budget": {"share": 0.4, "renders": 400},
        "repair_sha256": "r" * 64,
        "order_sha256": "o" * 64,
        "draws": DRAWS,
        "seed": ANALYSIS_SEED,
        "gain": {"total": 6.7, "mean": 0.0067, "median": 0.004, "share_positive": 0.565},
        "orderings": orderings,
        "out_of_pilot": {"captions": CAPTIONS - PILOT, "r2_predicted": 0.56},
    }
    write_json(metrics / "selection_analysis.json", record)
    write_csv(metrics / "gain_hist.csv", gain_hist())


def gain_hist() -> list[dict]:
    """A bell of captions per gain bin for all captions (one caption in each outer bin, so the
    outer bins are the tails a figure leaves out) and a smaller one, shifted up and never above
    it, for the selected ones."""
    bins = [round(-0.04 + 0.005 * index, 10) for index in range(24)]
    bell = [
        int(1000 * np.exp(-(((low + 0.0025) / 0.02) ** 2))) + 1 for low in bins
    ]  # captions per bin of all captions
    everyone = [1, *bell[1:-1], 1]
    chosen = [
        min(count, int(400 * np.exp(-(((low + 0.0025 - 0.01) / 0.02) ** 2))) + 1)
        for count, low in zip(everyone, bins, strict=True)
    ]
    return [
        {"set": name, "bin_low": low, "bin_high": round(low + 0.005, 10), "captions": count}
        for name, counts in (("all", everyone), ("selected", chosen))
        for low, count in zip(bins, counts, strict=True)
    ]
