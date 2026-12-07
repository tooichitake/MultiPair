"""The figure of the evaluation stage: the window curves of one arm (PNG, paper standard of
``viz.style``).

The function takes plain data (dicts) and an output path, draws one figure and returns the written
PNG path. Nothing here computes a statistic; the numbers come from the stage's records.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..benchmarks import domain_title
from ..evaluation.labels import SCALE, metric_label
from ..evaluation.selection import SELECTION_METRIC
from .style import (
    INK,
    MUTED,
    TWO_COLUMN,
    method_color,
    method_label,
    method_linestyle,
    new_figure,
    plot_style,
    save_figure,
    style_axis,
)


def _mean_curve(
    windows_by_seed: Sequence[Sequence[Mapping[str, float]]], metric: str
) -> tuple[np.ndarray, np.ndarray]:
    """(windows, seed-mean of 100 x metric) over the windows every seed has."""
    values: dict[float, list[float]] = {}
    for windows in windows_by_seed:
        for row in windows:
            values.setdefault(row["window"], []).append(SCALE * row[metric])
    keys = sorted(k for k, v in values.items() if len(v) == len(windows_by_seed))
    return np.asarray(keys), np.asarray([np.mean(values[k]) for k in keys])


def _line(method: str) -> dict[str, str]:
    return {"color": method_color(method), "linestyle": method_linestyle(method)}


def plot_window_curves(
    curves: Mapping[tuple[str, int], Sequence[Mapping[str, float]]],
    path: Path | str,
    *,
    domain: str,
    chosen: Mapping[tuple[str, int], int],
) -> Path:
    """The CIDEr (x 100) of every fit in ``domain`` over its windows.

    ``curves[(method, seed)]`` lists the fit's windows (``window`` and ``CIDEr`` of each, in the
    domain); a method has one colour and one legend entry (seeds are thin lines under the seed
    mean). ``chosen[(method, seed)]`` is the window the selection rule reads the fit at (the one
    of the domain's benchmark), marked with a star.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    metric = SELECTION_METRIC
    methods = list(dict.fromkeys(method for method, _ in curves))
    seeds = {m: [w for (mm, _), w in curves.items() if mm == m] for m in methods}
    means = {m: _mean_curve(seeds[m], metric) for m in methods}
    with plot_style():
        figure = new_figure(TWO_COLUMN, 2.5)
        axis = figure.subplots(1, 1)
        for method in methods:
            style = _line(method)
            if len(seeds[method]) > 1:
                for windows in seeds[method]:
                    axis.plot(
                        [row["window"] for row in windows],
                        [SCALE * row[metric] for row in windows],
                        linewidth=0.9,
                        alpha=0.45,
                        **style,
                    )
            keys, values = means[method]
            axis.plot(keys, values, linewidth=1.4, marker="o", markersize=2.5, **style)
        for (method, seed), window in chosen.items():
            row = next((r for r in curves[method, seed] if r["window"] == window), None)
            if row is None:
                continue
            axis.scatter(
                window,
                SCALE * row[metric],
                marker="*",
                s=60,
                color=method_color(method),
                edgecolor=INK,
                linewidth=0.8,
                zorder=5,
            )
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set(xlabel="Window", ylabel=f"{domain_title(domain)} {metric_label(metric)} (x100)")
        style_axis(axis)
        handles = [
            Line2D([], [], linewidth=1.4, label=method_label(m), **_line(m)) for m in methods
        ]
        if chosen:
            star = {"marker": "*", "color": INK, "markerfacecolor": MUTED, "markersize": 7}
            handles.append(Line2D([], [], linestyle="none", label="chosen window", **star))
        if curves:
            figure.legend(handles=handles, loc="outside right center")
        return save_figure(figure, path)
