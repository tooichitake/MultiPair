"""The tables of the pairing stage that its notebook shows (DataFrames of a finished stage
directory)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..selection.priority import PRIORITY_GROUPS
from ..utils.io import load_npz, read_json
from ..viz.style import display_number
from . import layout

if TYPE_CHECKING:
    import pandas as pd


def pairing_table(summary: dict) -> pd.Series:
    """The arm's counts (``PairingSummary``), one row per quantity."""
    import pandas as pd

    counts = summary["pairing"]
    rows = {label: counts.get(field) for field, label in PAIRING_ROWS}
    for size, number in counts["pictures_per_caption"].items():
        rows[f"captions with {size} picture(s)"] = number
    return pd.Series({name: display_number(value) for name, value in rows.items()}, name="arm")


def gates_table(directory: Path, summary: dict) -> pd.Series:
    """Gate P of the plan, one row per quantity, at full precision (the values a person compares
    with the plan's reference at the stop after the main arm's stage 04): the render set's
    ``render_rows_sha256`` and row count with its groups (``identity.json``, ``summary.json``
    ``pool``), the front-end key (``front_end.json``), ``min_score``, ``cut_score`` and the
    reuse weight, then every number of ``summary.json`` ``gates``."""
    import pandas as pd

    identity = read_json(directory / layout.IDENTITY)
    front = read_json(directory / "front_end.json")
    counts = summary["pairing"]
    groups = summary["pool"].get("priority", {})
    rows: dict[str, object] = {
        "render set sha256 (int64 rows)": identity["render_rows_sha256"],
        "render set rows": identity["render_rows"],
        **{f"group: {name}": groups[name] for name in PRIORITY_GROUPS if name in groups},
        "front-end key": front.get("key") or front["source"],
        "min score": counts["min_score"],
        "cut score": counts["cut_score"],
        "reuse weight": counts["reuse_weight"],
        **{f"gate: {name}": value for name, value in summary["gates"].items()},
    }
    return pd.Series({name: str(value) for name, value in rows.items()}, name="gate")


def render_gain_table(summary: dict) -> pd.DataFrame:
    """The render gain of the render set, one row per quantity, one column for the whole set and
    one per group of a priority set (empty for an arm without renders)."""
    import pandas as pd

    gain = summary["render_gain"]
    if gain is None:
        return pd.DataFrame()
    labels = {
        "captions": "captions in the render set",
        "mean_fit_sd": "mean cosine, caption / pool picture",
        "mean_fit_render": "mean cosine, caption / render",
        "mean_gain": "mean gain (render - pool picture)",
        "median_gain": "median gain",
        "share_gain_positive": "share of captions with a closer render",
    }
    columns = {"whole set": gain, **(gain.get("groups") or {})}
    return pd.DataFrame(
        {
            column: {label: display_number(values[field]) for field, label in labels.items()}
            for column, values in columns.items()
        }
    )


def pool_table(summary: dict) -> pd.Series:
    import pandas as pd

    pool, invariants = summary["pool"], summary["invariants"]
    rows = {
        "SD pictures": pool["sd_pictures"],
        "renders in the pool": pool["renders"],
        "renders used by a pair": pool["renders_in_pairs"],
        **{f"priority: {name}": value for name, value in pool.get("priority", {}).items()},
        "invariants checked": len(invariants),
        "invariants failed": sum(not passed for passed in invariants.values()),
    }
    cells = {  # a text field (the hash of the order) is shown as it is
        name: value if isinstance(value, str) else display_number(value)
        for name, value in rows.items()
    }
    return pd.Series(cells, name="pool")


def metrics_table(summary: dict) -> pd.DataFrame:
    """Chosen data-side metrics, one column per scope (all pairs, render, own, other pictures)."""
    import pandas as pd

    fields = {
        "pairs": "pairs",
        "unique_images": "unique images",
        "effective_images": "effective images exp(H)",
        "max_reuse": "max pairs per image",
        "gini_used": "Gini of image use",
        "vendi_pairs": "Vendi score of the pairs' images",
        "frechet_to_real_validation": "Frechet distance to real validation images",
        "prdc_precision": "PRDC precision",
        "prdc_coverage": "PRDC coverage",
    }
    frame = pd.DataFrame(
        {
            scope: {label: values.get(field) for field, label in fields.items()}
            for scope, values in summary["data_metrics"].items()
        }
    )
    return frame.map(display_number)


def weight_table(directory: Path) -> pd.DataFrame:
    """Every solved weight of the arm's own search (empty for an arm without a flow)."""
    import pandas as pd

    path = directory / layout.TRADEOFF / "selection.json"
    if not path.is_file():
        return pd.DataFrame()
    selection = read_json(path)
    frame = pd.DataFrame(selection["points"]).rename(
        columns={
            "weight": "w",
            "knee_score": "y - x",
            "effective_images": "effective images y",
            "mean_loss_vs_own_best": "mean score loss x",
            "max_reuse": "max pairs per image",
        }
    )
    frame["selected"] = frame["w"] == selection["chosen_weight"]
    return frame


def render_set_table(directory: Path) -> pd.DataFrame:
    """The first renders of the set (caption row, image row, image id)."""
    import pandas as pd

    columns = load_npz(directory / layout.RENDER_ROWS)
    return pd.DataFrame({name: values[:10] for name, values in columns.items()})


PAIRING_ROWS = (  # PairingSummary field -> row label of the notebook table
    ("captions", "captions"),
    ("min_score", "minimum score of the first flow (SynC's lowest kept score)"),
    ("keep_count", "pairs kept after the first flow (SynC's count)"),
    ("cut_score", "cut score (lowest kept score)"),
    ("reuse_weight", "reuse weight w"),
    ("first_flow_left", "captions that left the first flow"),
    ("pairs", "training pairs"),
    ("captions_with_pairs", "captions with a pair"),
    ("own_pairs", "own pictures"),
    ("other_pairs", "pictures of other captions"),
    ("captions_with_both", "captions with both"),
    ("mean_round_trip_own", "mean round trip, own pictures"),
    ("mean_round_trip_other", "mean round trip, other pictures"),
    ("render_share", "share of the pairs whose picture is a render"),
    ("effective_images", "effective images exp(H)"),
    ("max_reuse", "max pairs per image"),
)
