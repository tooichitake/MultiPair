"""Figure of the render selector: the pilot's labels and what the ranking puts first (PNG, paper
standard of ``viz.style``).

Takes plain arrays and an output path, draws one figure and returns the written PNG path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from .style import (
    INK,
    PALETTE,
    SECONDARY_INK,
    TWO_COLUMN,
    new_figure,
    panel_letters,
    plot_style,
    save_figure,
    style_axis,
)


def prefix_means(
    values: np.ndarray, order: np.ndarray, points: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """``(share, mean)``: the mean of ``values`` over the first ``share`` of the ranking, at
    ``points`` log-spaced shares."""
    ranked = np.asarray(values, dtype=np.float64)[np.asarray(order)]
    sizes = np.unique(np.geomspace(1, len(ranked), points).astype(np.int64))
    running = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return sizes / len(ranked), running[sizes - 1]


def plot_selection(
    pilot_gain: np.ndarray,
    predicted_gain: np.ndarray,
    order: np.ndarray,
    path: Path | str,
) -> Path:
    """(a) the pilot's gain labels, (b) the mean predicted gain of the captions ranked first."""
    fractions, means = prefix_means(predicted_gain, order)
    with plot_style():
        figure = new_figure(TWO_COLUMN, 2.4)
        left, right = axes = figure.subplots(1, 2)
        left.hist(pilot_gain, bins=40, color=PALETTE[0], linewidth=0)
        left.axvline(0.0, color=SECONDARY_INK, linewidth=0.8)
        left.xaxis.set_major_locator(MaxNLocator(5))
        left.set(xlabel="Gain (SigLIP2 cosine, render minus SD picture)", ylabel="Pilot captions")
        right.plot(100 * fractions, means, color=PALETTE[0])
        right.axhline(float(np.mean(predicted_gain)), color=INK, linewidth=0.6, linestyle=":")
        right.set_xscale("log")
        right.set(xlabel="Captions ranked first (%)", ylabel="Mean predicted gain")
        for axis in axes:
            style_axis(axis)
        panel_letters(axes)
        return save_figure(figure, path)
