"""Report tables (pandas DataFrames) of the evaluation stage and its notebook.

Every function takes plain data (dicts, the records of stage 06) and returns a DataFrame. Nothing
here computes a statistic; the numbers come from the metric modules and the stage's records. The
figures are in ``viz.evaluation`` and ``viz.curation``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..benchmarks import benchmark_spec
from ..metrics.reuse import ReuseStatistics
from ..viz.style import method_label
from .labels import SCALE, metric_label
from .selection import SELECTION_METRIC

# --------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------


def fit_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """The fit rows of ``review.json``: per benchmark the chosen window and its CIDEr (x100), the
    pair count and the train time in hours."""
    columns: dict[str, list[Any]] = {
        "Method": [method_label(row["method"]) for row in rows],
        "Seed": [row["seed"] for row in rows],
    }
    for name in dict.fromkeys(name for row in rows for name in row["chosen"]):
        title = benchmark_spec(name).title
        chosen = [row["chosen"].get(name) for row in rows]
        columns[f"{title} chosen window"] = [c["window"] if c else None for c in chosen]
        columns[f"{title} CIDEr (x100)"] = [
            SCALE * c[SELECTION_METRIC] if c else None for c in chosen
        ]
    columns["Pairs"] = [row["pairs"] for row in rows]
    columns["Train hours"] = [row["train_seconds"] / 3600 for row in rows]
    return pd.DataFrame(columns)


def selection_table(selection: Mapping[str, Any]) -> pd.DataFrame:
    """``selection.json`` as a table: one row per fit and benchmark with the chosen window, its
    step and its CIDEr (x100)."""
    return pd.DataFrame(
        [
            {
                "Seed": int(seed),
                "Benchmark": benchmark_spec(name).title,
                "Window": choice["window"],
                "Step": choice["step"],
                f"{metric_label(selection['metric'])} (x100)": SCALE * choice[selection["metric"]],
            }
            for seed, by_benchmark in selection["fits"].items()
            for name, choice in by_benchmark.items()
        ]
    )


def seed_table(readings: pd.DataFrame, arm: str, domain: str) -> pd.DataFrame:
    """Every metric of one arm in one domain, a row per seed and the mean (x100), with the window
    each seed was read at."""
    rows = readings[(readings["arm"] == arm) & (readings["domain"] == domain)]
    table = rows.pivot(index="seed", columns="metric", values="value")
    ordered = list(dict.fromkeys(rows["metric"]))
    table = SCALE * table.loc[list(dict.fromkeys(rows["seed"])), ordered]
    table.columns = pd.Index([metric_label(metric) for metric in ordered], name="Metric")
    windows = rows.drop_duplicates("seed").set_index("seed")["window"].astype("Int64")
    table.insert(0, "Window", windows.reindex(table.index))
    return table.rename_axis("Seed")


def summary_table(
    summaries: Mapping[str, Mapping[str, Any]], *, columns: Sequence[str] = ()
) -> pd.DataFrame:
    """Methods x summary fields (e.g. ``caption_diversity(...).summary`` of every method)."""
    rows = []
    for method, summary in summaries.items():
        selected = columns or [key for key, value in summary.items() if np.isscalar(value)]
        rows.append({"Method": method_label(method), **{key: summary.get(key) for key in selected}})
    return pd.DataFrame(rows)


def reuse_table(statistics: Mapping[str, ReuseStatistics]) -> pd.DataFrame:
    """Image-reuse summary per method (pairs, unique and effective images, max reuse, Gini...)."""
    return summary_table({method: stats.summary() for method, stats in statistics.items()})
