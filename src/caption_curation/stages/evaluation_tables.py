"""What the evaluation notebook reads from the stage's output: the arm's selection and readings and
its review figures, in the order the notebook shows them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..benchmarks import domains_of
from ..context import RunContext
from ..utils.io import read_json


def review_files(ctx: RunContext) -> dict[str, list[Path]]:
    """The review figures of this arm: ``curves`` (the window curves of every domain) and
    ``reuse`` (the image-reuse figure and table)."""
    review = ctx.output / "review"
    return {
        "curves": [
            review / f"curves_{domain}.png"
            for domain in domains_of(ctx.config.evaluation.benchmarks)
        ],
        "reuse": [review / "reuse.png", review / "reuse.csv"],
    }


def selection(ctx: RunContext) -> dict:
    """``selection.json`` of this arm."""
    return read_json(ctx.output / "selection.json")


def arm_readings(ctx: RunContext) -> pd.DataFrame:
    """``readings.csv`` of this arm."""
    return pd.read_csv(ctx.output / "readings.csv")
