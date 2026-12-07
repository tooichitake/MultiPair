"""Figures of the data side: how often images are reused, the reuse-weight trade-off and the
retention by image rarity (PNG, paper standard of ``viz.style``).

Every function takes plain data and an output path, draws one figure and returns the written PNG
path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..metrics.reuse import ReuseStatistics
from .style import (
    INK,
    ONE_COLUMN,
    PALETTE,
    SECONDARY_INK,
    TWO_COLUMN,
    method_color,
    method_label,
    method_linestyle,
    new_figure,
    panel_letters,
    plot_style,
    save_figure,
    style_axis,
)

if TYPE_CHECKING:
    from matplotlib.ticker import FuncFormatter

_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h", "*")


def plot_bin_curves(
    curves: Mapping[str, Sequence[float]],
    path: Path | str,
    *,
    ylabel: str,
    xlabel: str = "Image rarity quintile",
    scale: float = 1.0,
) -> Path:
    """One line per method over ordered bins (e.g. CIDEr or retention by rarity quintile).

    Methods that coincide stay visible: each gets its own marker and a small horizontal offset
    inside its bin (the bin itself is the tick).
    """
    count = max(len(values) for values in curves.values())
    names = list(curves)
    offsets = np.linspace(-0.18, 0.18, len(names)) if len(names) > 1 else np.zeros(1)
    arrays = {m: np.asarray(v, dtype=float) for m, v in curves.items()}
    with plot_style():
        figure = new_figure(ONE_COLUMN, 2.6)
        axis = figure.subplots()
        for index, (method, values) in enumerate(arrays.items()):
            axis.plot(
                np.arange(len(values)) + offsets[index],
                scale * values,
                marker=_MARKERS[index % len(_MARKERS)],
                markersize=4,
                linewidth=1.2,
                color=method_color(method),
                linestyle=method_linestyle(method),
                label=method_label(method),
            )
        axis.set_xticks(range(count), [str(index + 1) for index in range(count)])
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.margins(y=0.08)
        style_axis(axis)
        if len(curves) >= 2:
            axis.legend(loc="best")
        return save_figure(figure, path)


def plot_reuse(
    statistics: Mapping[str, ReuseStatistics],
    path: Path | str,
) -> Path:
    """Reuse histogram (images used exactly k times) and pair survival (pairs on images >= k).

    Pool images no pair uses (k = 0, off a log axis) are named in the legend as a share of the pool.
    """
    with plot_style():
        figure = new_figure(TWO_COLUMN, 2.7)
        histogram_axis, survival_axis = figure.subplots(1, 2)
        for method, stats in statistics.items():
            reuse = np.arange(len(stats.histogram))
            used = (reuse > 0) & (stats.histogram > 0)
            label = method_label(method)
            if stats.pool_images:
                unused = stats.pool_images - stats.unique_images
                label += f" ({unused / stats.pool_images:.0%} unused)"
            style = {
                "color": method_color(method),
                "linestyle": method_linestyle(method),
                "label": label,
            }
            histogram_axis.plot(
                reuse[used], stats.histogram[used], marker="o", markersize=2.5, **style
            )
            k = np.arange(1, len(stats.survival_pairs) + 1)
            survival_axis.step(k, stats.survival_pairs, where="post", **style)
        histogram_axis.set(
            xscale="log",
            yscale="log",
            xlabel="Pairs per image k",
            ylabel="Images used k times",
        )
        survival_axis.set(
            xscale="log",
            xlabel="Pairs per image k",
            ylabel="Pairs on images used \u2265 k",
            ylim=(0, 1.02),
        )
        for axis in (histogram_axis, survival_axis):
            style_axis(axis)
        if statistics:
            figure.legend(
                *survival_axis.get_legend_handles_labels(), loc="outside lower center", ncol=1
            )
        panel_letters([histogram_axis, survival_axis])
        return save_figure(figure, path)


def plot_weight_tradeoff(
    weights: Sequence[float],
    score_loss: Sequence[float],
    effective_images: Sequence[float],
    path: Path | str,
    *,
    knee_weight: float | None = None,
    knee_scores: Sequence[float] | None = None,
    unused_share: Sequence[float] | None = None,
) -> Path:
    """The w trade-off: score loss (x) against effective images (y); the ends are labeled by w and
    the selected knee is circled. With ``knee_scores`` (the Kneedle score of every point) and
    ``unused_share`` (the share of pool images no pair uses) two more panels show both against w
    on a symmetric log axis."""
    weights = np.asarray(weights, dtype=float)
    loss = np.asarray(score_loss, dtype=float)
    effective = np.asarray(effective_images, dtype=float)
    order = np.argsort(weights)
    side = [
        (name, np.asarray(values, dtype=float), label)
        for name, values, label in (
            ("knee", knee_scores, "Kneedle score"),
            ("unused", unused_share, "Pool images unused"),
        )
        if values is not None
    ]
    with plot_style():
        figure = new_figure(TWO_COLUMN if side else ONE_COLUMN, 2.7)
        axes = np.atleast_1d(
            figure.subplots(1, 1 + len(side), width_ratios=[1.5] + [1] * len(side))
        )
        axis = axes[0]
        axis.plot(loss[order], effective[order], color=PALETTE[0], marker="o", zorder=2)
        # Only the two ends are labeled: the solved weights crowd the knee and are listed in the
        # selection record; the selected weight is named in the legend.
        for number in (0, len(order) - 1):
            axis.annotate(
                f"w={weights[order][number]:g}",
                (loss[order][number], effective[order][number]),
                xytext=(6, -12) if number == 0 else (-6, -14),
                ha="left" if number == 0 else "right",
                textcoords="offset points",
                color=SECONDARY_INK,
            )
        if knee_weight is not None:
            match = np.flatnonzero(np.isclose(weights, knee_weight))
            if match.size == 0:
                raise ValueError(f"The knee weight {knee_weight} is not among the solved weights")
            index = match[0]
            axis.scatter(
                loss[index],
                effective[index],
                s=70,
                facecolor="none",
                edgecolor=INK,
                linewidth=1.2,
                zorder=3,
                label=f"knee, w = {knee_weight:.3g}",
            )
            axis.legend(loc="lower right")
        axis.set(
            xlabel="Mean score loss",
            ylabel="Effective images",
        )
        axis.yaxis.set_major_formatter(_thousands())
        style_axis(axis, grid_axis="both")
        for panel, (name, values, label) in zip(axes[1:], side, strict=True):
            panel.plot(weights[order], values[order], color=PALETTE[0], marker="o", zorder=2)
            if knee_weight is not None:
                panel.axvline(knee_weight, color=INK, linestyle="--", linewidth=0.8, zorder=1)
            panel.set_xscale("symlog", linthresh=0.01)
            panel.set_xlim(0, 1.2)
            panel.set_xticks([0, 0.01, 0.1, 1], ["0", "0.01", "0.1", "1"])
            panel.set(xlabel="w", ylabel=label)
            if name == "unused":
                panel.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
            style_axis(panel, grid_axis="both")
        if side:
            panel_letters(axes)
        return save_figure(figure, path)


def _thousands() -> FuncFormatter:
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda value, _: f"{value:,.0f}")
