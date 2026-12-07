"""The tables of the features-and-assignment stage that its notebook shows (DataFrames of a
finished stage directory)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..assignment.knee import (
    KNEE_X,
    KNEE_Y,
    min_max,
)
from ..registry import METHODS
from ..utils.io import load_npz, read_json
from ..viz.style import display_number
from . import layout
from .layout import METRICS

METHOD_ORDER = tuple(spec.name for spec in METHODS if spec.pairing is None)  # the stage-02 arms
METHOD_ROWS = (  # methods.csv column -> row label of the notebook table
    ("pairs", "pairs"),
    ("unique_images", "unique images"),
    ("effective_images", "effective images exp(H)"),
    ("max_reuse", "max pairs per image"),
    ("gini_used", "Gini of image use"),
    ("vendi_pairs", "Vendi score of the pairs' images"),
    ("frechet_to_real_validation", "Frechet distance to real validation images"),
    ("prdc_precision", "PRDC precision"),
    ("prdc_coverage", "PRDC coverage"),
    ("words_kept_share", "word types kept (share)"),
    ("concepts_kept_share", "concept types kept (share)"),
    ("words_js_to_source", "word JS divergence to source (nats)"),
    ("concepts_js_to_source", "concept JS divergence to source (nats)"),
)


def _methods(directory: Path) -> list[str]:
    return [m for m in METHOD_ORDER if (layout.method_dir(directory, m) / "summary.json").is_file()]


def weight_selection(directory: Path) -> pd.Series:
    """The registered rule and the reuse weight it selected."""
    selection = read_json(directory / layout.TRADEOFF / "selection.json")
    return pd.Series(
        {"rule": selection["rule"], "selected w": selection["chosen_weight"]}, name="reuse weight"
    )


def figures(directory: Path) -> dict[str, Path]:
    """The stage's figures by name: the weight trade-off and, over the methods, image reuse and
    concept retention by source frequency."""
    return {
        "tradeoff": directory / layout.TRADEOFF / "tradeoff.png",
        "reuse": directory / METRICS / "reuse.png",
        "retention": directory / METRICS / "retention_by_rarity.png",
    }


def tradeoff_table(directory: Path) -> pd.DataFrame:
    """Every solved weight with its x, y, the normalized x and y of the Kneedle rule and which
    weight was selected."""
    selection = read_json(directory / layout.TRADEOFF / "selection.json")
    points = pd.DataFrame(selection["points"])

    return pd.DataFrame(
        {
            "w": points["weight"],
            "mean score loss x": points[KNEE_X],
            "effective images y": points[KNEE_Y],
            "x normalized": min_max(points[KNEE_X].to_numpy()),
            "y normalized": min_max(points[KNEE_Y].to_numpy()),
            "y - x": points["knee_score"],
            "max pairs per image": points["max_reuse"],
            "selected": points["weight"] == selection["chosen_weight"],
        }
    )


def methods_table(directory: Path) -> pd.DataFrame:
    """Chosen rows of ``metrics/methods.csv``, one column per method (the CSV keeps every field)."""
    frame = pd.read_csv(directory / METRICS / "methods.csv").set_index("method")
    for kind in ("words", "concepts"):
        if f"{kind}_types_kept" in frame:
            frame[f"{kind}_kept_share"] = frame[f"{kind}_types_kept"] / frame[f"{kind}_types_total"]
    columns = [column for column, _ in METHOD_ROWS]
    table = frame.reindex(columns=columns).T
    table.index = [label for _, label in METHOD_ROWS]
    return table.map(display_number)


def use_table(directory: Path) -> pd.DataFrame:
    """Caption retention and image use per method. A method that keeps every caption sits at
    100% retention; the unused images (k = 0 pairs) are not drawn on the log-scale reuse figure."""
    captions = len(load_npz(directory / layout.CAPTION_BEST)["best_score"])
    rows = {}
    for method in _methods(directory):
        summary = read_json(layout.method_dir(directory, method) / "summary.json")
        reuse = summary["reuse"]
        rows[method] = {
            "captions kept (share)": summary["pairs"] / captions,
            "images unused (share)": 1 - reuse["unique_images"] / reuse["pool_images"],
            "images used once (share of used)": reuse["images_used_once_share"],
            "max pairs per image": reuse["max_reuse"],
        }
    return pd.DataFrame(rows).map(display_number)


def pairing_quality_table(directory: Path) -> pd.DataFrame:
    """Round-trip score of every method's pairs against each caption's own best candidate, for
    every method on the same footing."""
    rows = {}
    for method in _methods(directory):
        summary = read_json(layout.method_dir(directory, method) / "summary.json")
        scores = summary["pairing_scores"]
        rows[method] = {
            "pairs": scores["pairs"],
            "pairs with a round-trip score": scores["scored_pairs"],
            "mean round-trip score": scores["mean_score"],
            "mean score loss vs own best": scores[KNEE_X],
            "pairs not on the best candidate (share)": scores["share_not_on_best"],
        }
    return pd.DataFrame(rows).map(display_number)


def tie_tables(directory: Path) -> tuple[pd.Series, pd.DataFrame]:
    """(headline Series, DataFrame): how many captions tie on their best candidate and what a
    random tie-break does to image use, next to the first-candidate argmax and the flow."""
    ties = read_json(directory / "ties.json")
    sizes = np.asarray(ties["tie_size_histogram"])
    headline = pd.Series(
        {
            "captions with tied best candidates": display_number(ties["captions_with_tied_best"]),
            "share of captions": display_number(ties["share_with_tied_best"]),
            "largest tie": display_number(int(np.flatnonzero(sizes).max())),
        },
        name="ties on the best candidate",
    )
    rows = {"argmax, first candidate": ties["first_candidate_argmax"]}
    rows["argmax, random tie-break"] = ties["random_tie_break"]
    rows["flow"] = read_json(layout.method_dir(directory, "flow") / "summary.json")
    fields = {
        "unique_images": "unique images",
        "effective_images": "effective images exp(H)",
        "max_reuse": "max pairs per image",
        KNEE_X: "mean score loss vs own best",
    }
    table = pd.DataFrame(
        {name: {label: row[key] for key, label in fields.items()} for name, row in rows.items()}
    )
    return headline, table.map(display_number)


def concept_coverage_table(directory: Path) -> pd.DataFrame:
    """Concept types per source-frequency bin (numeric order) and the share each method keeps.
    Rare (at most 20 captions) is a coarse cut: 1, 2-5 and 6-20 are separate rows here."""
    path = directory / METRICS / "concept_coverage.csv"
    if path.stat().st_size == 0:  # no spaCy pipeline: the stage wrote no rows
        return pd.DataFrame()
    frame = pd.read_csv(path, dtype={"source_frequency": str})
    keys = ["concept_kind", "source_frequency"]
    first = frame[frame["method"] == frame["method"].iloc[0]]
    order = pd.MultiIndex.from_frame(first[keys])
    retention = frame.pivot_table(
        index=keys, columns="method", values="concept_retention_rate", sort=False
    ).reindex(order)
    retention.insert(0, "concept types", first.set_index(keys)["concepts"].reindex(order))
    retention.index.names = ["concept kind", "captions mentioning it"]
    return retention.map(display_number)
