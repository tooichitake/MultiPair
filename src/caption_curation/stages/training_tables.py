"""The tables of the training stage that its notebook shows."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..benchmarks import parent_of
from ..context import RunContext
from ..evaluation.selection import SELECTION_METRIC, choose_all
from ..utils.io import read_json, read_jsonl
from ..viz.style import dataset_label
from . import layout


def fit_row(directory: Path, job: dict) -> dict:
    """One row of the fit table: budget, the window each benchmark's CIDEr chooses, times and peak
    memory of a fit.

    Decode seconds come from the per-window summaries and the memory from the resource readings
    (process-tree PSS); a fit without any window summary or reading leaves its field out.
    """
    summaries = [
        read_json(summary) for summary in sorted(directory.glob("windows/window_*/summary.json"))
    ]
    pss = [
        event["process_tree_pss_bytes"] for event in read_jsonl(directory / "resource_events.jsonl")
    ]
    own = job["own_benchmark"]
    row = {
        "seed": job["seed"],
        "steps": job["steps"],
        "windows": len(job["windows"]),
        "own_benchmark": own,
        "best_window": job["best"]["window"],
        "best_step": job["best"]["step"],
        f"best_{SELECTION_METRIC}": job["best"][SELECTION_METRIC],
        "chosen": {
            name: asdict(choice)
            for name, choice in choose_all(job["windows"], job["benchmarks"]).items()
        },
        "train_seconds": job["train_seconds"],
        "passes_over_pairs": job["passes_over_pairs"],
    }
    if summaries:
        row["window_seconds"] = float(np.mean([summary["seconds"] for summary in summaries]))
    if pss:
        row["peak_memory_bytes"] = int(max(pss))
    return row


def fit_table(summary: dict) -> pd.DataFrame:
    """The fits of a stage summary as a table: the window and CIDEr (x100) chosen on each
    benchmark, train hours, seconds per window (every benchmark decoded and scored) and peak
    process-tree memory (GiB)."""
    rows = []
    for row in summary["fit_rows"]:
        rows.append(
            {
                "Seed": row["seed"],
                "Steps": row["steps"],
                "Windows": row["windows"],
                **{
                    f"{dataset_label(name)} chosen window (CIDEr x100)": (
                        f"{choice['window']} ({100 * choice['CIDEr']:.2f})"
                    )
                    for name, choice in row["chosen"].items()
                },
                "Train hours": row["train_seconds"] / 3600,
                "Seconds per window": row.get("window_seconds"),
                "Peak memory (GiB)": row["peak_memory_bytes"] / 2**30
                if "peak_memory_bytes" in row
                else None,
            }
        )
    return pd.DataFrame(rows)


def window_table(job: dict) -> pd.DataFrame:
    """The CIDEr (x100) of every window on every domain of the fit (each benchmark and each
    subset of NoCaps), one row per window and domain. ``chosen`` marks the window whose CIDEr
    chose the domain's benchmark (the subsets are read at the window of their benchmark)."""
    chosen = choose_all(job["windows"], job["benchmarks"])
    rows = []
    for window in job["windows"]:
        for domain, value in window[SELECTION_METRIC].items():
            rows.append(
                {
                    "window": window["window"],
                    "step": window["step"],
                    "domain": domain,
                    "CIDEr_x100": 100 * value,
                    "chosen": window["window"] == chosen[parent_of(domain)[0].name].window,
                }
            )
    return pd.DataFrame(rows)


def budget_table(summary: dict) -> pd.DataFrame:
    """The common step budget and the pair count of the method as a one-row table."""
    budget = summary["budget"]
    passes = [row["passes_over_pairs"] for row in summary["fit_rows"]]
    return pd.DataFrame(
        [
            {
                "Pairs": summary["pairs"],
                "Batch size": budget["batch_size"],
                "Windows": budget["windows"],
                "Steps per window": budget["steps_per_window"],
                "Total steps": budget["total_steps"],
                "Passes over the pairs": passes[0] if passes else None,
            }
        ]
    )


def curve_paths(ctx: RunContext, method: str) -> list[Path]:
    """The training-curve figure of each seed's fit."""
    return [
        layout.fit_dir(ctx, method, seed) / "training_curves.png"
        for seed in ctx.config.training.seeds
    ]


def window_scores(ctx: RunContext, method: str) -> pd.DataFrame:
    """``window_scores.csv`` of every seed's fit as one table, a block of rows per seed."""
    windows = [
        pd.read_csv(layout.fit_dir(ctx, method, seed) / "window_scores.csv").assign(Seed=seed)
        for seed in ctx.config.training.seeds
    ]
    return pd.concat(windows, ignore_index=True)
