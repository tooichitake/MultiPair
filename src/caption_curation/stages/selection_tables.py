"""The tables of the selection stage that its notebook shows (DataFrames of a finished stage
directory)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..viz.style import display_number
from .layout import FIGURES

if TYPE_CHECKING:
    import pandas as pd


def pilot_table(summary: dict) -> pd.Series:
    """The pilot, its labels and the ridge fitted on them, one row per quantity."""
    import pandas as pd

    labels, model = summary["pilot"]["labels"], summary["model"]
    rows = {
        "pilot captions": summary["pilot"]["size"],
        "mean gain (render minus SD picture)": labels["mean"],
        "std of the gain": labels["std"],
        "share of captions whose render fits better": labels["share_positive"],
        "mean SigLIP2 cosine of the SD pictures": labels["mean_fit_sd"],
        "mean SigLIP2 cosine of the renders": labels["mean_fit_render"],
        "design columns (features + text vector)": model["n_columns"],
        "ridge penalty": model["alpha"],
        "leave-one-out R2": model["loo_r2"],
        "training R2": model["train_r2"],
    }
    return pd.Series({name: display_number(value) for name, value in rows.items()}, name="pilot")


def flat_gates(gates: dict) -> dict:
    """The gates with the nested one (the pilot's renders) one row each,
    named ``gate.field``."""
    flat = {}
    for name, value in gates.items():
        if isinstance(value, dict):
            flat.update({f"{name}.{field}": item for field, item in value.items()})
        else:
            flat[name] = value
    return flat


def gates_table(summary: dict) -> pd.Series:
    import pandas as pd

    gates = flat_gates(summary["gates"])
    return (
        pd.Series(gates, name="gate")
        .map(lambda v: v if isinstance(v, str) else display_number(v))
        .to_frame()
    )


def figure_path(directory: Path) -> Path:
    return directory / FIGURES / "selection.png"
