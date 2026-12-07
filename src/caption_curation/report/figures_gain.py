"""The gain figure (``fig_gain``): the distribution of the alignment gain of a re-rendered image.

The density of the gain of a re-rendered image over the pool image for the main arm's selected
captions and for the captions it did not select (``gain_hist``: the counts of all captions and of
the selected share, in the same bins; each density is its count over its own total and the bin
width) and a dashed line at the mean gain of each set (``gain_means``, written in its key entry),
one panel one column wide with its key inside the axes. The figure is a function of the
tidy tables (``gain_figure``); the subtraction of the selected counts from all counts and the
normalisation are the only things computed here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..viz.style import MUTED, ONE_COLUMN, method_color, new_figure, plot_style, style_axis
from .errors import BadInputError
from .figures import figure_output, rows_of
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, FULL, MAIN, MAIN_CAPTIONER
from .study import Need

NAME = "fig_gain"
HEIGHT = 1.75  # inches
GAIN_TAIL = 0.001  # the panel covers all but this share of the captions on each side
LEGEND_ROOM = 1.5  # the top of the panel is this much above its highest bar


def _gain_bins(ctx: BuildContext) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(edges, captions per bin) of the gain histogram for all captions and for the main set."""
    rows = rows_of(ctx, NAME, "gain_hist", "the histogram of the gain", profile=COCO)
    bins = {}
    for name in ("all", "selected"):
        chosen = sorted((r for r in rows if r["set"] == name), key=lambda r: r["bin_low"])
        if not chosen:
            raise BadInputError(
                "gain_hist", f"has no bins of the set {name}", repair="Run stage 04"
            )
        low, high = [r["bin_low"] for r in chosen], [r["bin_high"] for r in chosen]
        if not np.allclose(low[1:], high[:-1]):
            raise BadInputError("gain_hist", f"the bins of {name} have gaps", repair="Run stage 04")
        bins[name] = (np.asarray([*low, high[-1]]), np.asarray([r["captions"] for r in chosen]))
    return bins


def _central(edges: np.ndarray, captions: np.ndarray) -> tuple[float, float]:
    """The edges of the bins that hold all but ``GAIN_TAIL`` of the captions on each side."""
    share = np.cumsum(captions) / captions.sum()
    first = int(np.searchsorted(share, GAIN_TAIL, side="right"))
    last = int(np.searchsorted(share, 1 - GAIN_TAIL, side="left"))
    return float(edges[first]), float(edges[last + 1])


def _densities(bins: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """The density per bin of the selected and the not selected captions (``all`` minus
    ``selected`` counts); the two sets have the same bins."""
    edges, everyone = bins["all"]
    chosen_edges, chosen = bins["selected"]
    if not np.allclose(edges, chosen_edges) or np.any(chosen > everyone):
        raise BadInputError(
            "gain_hist",
            "the selected set has other bins than all captions, or more captions in a bin",
            repair="Run stage 04 of the arm that renders every caption again",
        )
    width = np.diff(edges)
    return {
        name: counts / (counts.sum() * width)
        for name, counts in (("selected", chosen), ("not selected", everyone - chosen))
    }


NOT_SELECTED_FILL = "#d6d4ce"  # the filled set; its mean line is the darker MUTED


def _budget(ctx: BuildContext) -> float:
    """The share of the captions the main arm re-renders, in percent."""
    (row,) = rows_of(
        ctx,
        NAME,
        "selection",
        "the render share of the main arm",
        profile=COCO,
        arm=MAIN,
        group="all",
    )
    return 100.0 * row["recipe_share"]


def _mean_gain(ctx: BuildContext, name: str) -> float:
    (row,) = rows_of(
        ctx, NAME, "gain_means", f"the mean gain of the {name} captions", profile=COCO, set=name
    )
    return row["mean_gain"]


def _gain_panel(axis: Any, ctx: BuildContext) -> None:
    """The densities of the gain of the selected and the not selected captions, a dashed line at
    each set's mean, and the key inside the panel."""
    bins = _gain_bins(ctx)
    densities = _densities(bins)
    edges = bins["all"][0]
    selected, rest = _mean_gain(ctx, "selected"), _mean_gain(ctx, "not_selected")
    color = method_color(MAIN)
    shown = (  # the filled set behind (zorder 1), the outline of the selected set in front
        ("not selected", f"Not selected (mean {rest:.3f})", rest, MUTED),
        ("selected", f"Selected {_budget(ctx):g}% (mean {selected:.3f})", selected, color),
    )
    for name, label, mean, line in shown:
        if name == "selected":
            artist = axis.stairs(densities[name], edges, fill=False, color=color, lw=1.4, zorder=3)
        else:
            artist = axis.stairs(
                densities[name], edges, fill=True, color=NOT_SELECTED_FILL, lw=0, zorder=1
            )
        artist.set_label(label)
        artist.set_gid(f"hist:{name}")
        axis.axvline(mean, color=line, lw=0.8, ls="--", zorder=2).set_gid(f"mean:{name}")
    top = max(density.max() for density in densities.values())  # the highest bar
    axis.set_xlim(*_central(*bins["all"]))
    axis.set_ylim(0, LEGEND_ROOM * top)
    axis.set(xlabel=r"Alignment gain $g(c)$", ylabel="Density")
    handles, labels = axis.get_legend_handles_labels()  # drawn behind first, listed selected first
    axis.legend(handles[::-1], labels[::-1], loc="upper right", handlelength=1.0)
    style_axis(axis, grid_axis="y")


def gain_figure(ctx: BuildContext) -> Any:
    """The figure: the histogram of the gain with its key inside the panel."""
    with plot_style():
        figure = new_figure(ONE_COLUMN, HEIGHT)
        _gain_panel(figure.add_subplot(), ctx)
    return figure


def _build(ctx: BuildContext) -> Built:
    return figure_output(NAME, gain_figure(ctx))


OUTPUTS = (
    Output(NAME, (f"figures/{NAME}.pdf",), (Need(COCO, MAIN_CAPTIONER, (MAIN, FULL)),), (), _build),
)
