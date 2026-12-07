"""Figures of the training stage (PNG, paper standard of ``viz.style``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from ..evaluation.selection import SELECTION_METRIC, choose_all
from .style import (
    INK,
    MUTED,
    PALETTE,
    TWO_COLUMN,
    dataset_label,
    new_figure,
    panel_letters,
    plot_style,
    save_figure,
    style_axis,
)

CURVE_POINTS = 200  # the loss curve is a moving average over len(losses) // CURVE_POINTS steps
OTHER_BENCHMARK_COLORS = (PALETTE[6], PALETTE[5], PALETTE[7])  # the benchmarks after the own


def _series(events: list[dict], field: str) -> tuple[np.ndarray, np.ndarray]:
    """(step, value) of every event."""
    rows = [(event["step"], event[field]) for event in events]
    return np.asarray([r[0] for r in rows]), np.asarray([r[1] for r in rows], dtype=np.float64)


def _smooth(steps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moving average over ``len(values) // CURVE_POINTS`` steps (at least one)."""
    window = max(1, len(values) // CURVE_POINTS)
    if not len(values):
        return steps, values
    return steps[window - 1 :], np.convolve(values, np.ones(window) / window, mode="valid")


def _loss_panel(axis: Any, events: Sequence[Mapping]) -> None:
    steps, values = _series(events, "loss")
    axis.plot(steps, values, color=PALETTE[0], alpha=0.25, linewidth=0.8)
    axis.plot(*_smooth(steps, values), color=PALETTE[0])
    axis.set(yscale="log", ylabel="Training loss")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def _rate_panel(axis: Any, events: Sequence[Mapping]) -> None:
    """Learning rate, with the gradient norm on a second axis when the events carry it."""
    steps, values = _series(events, "learning_rate")
    axis.plot(steps, values, color=PALETTE[1])
    axis.set(ylabel="Learning rate")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    steps, values = _series(events, "gradient_norm")
    if len(values):
        norm = axis.twinx()
        norm.plot(steps, values, color=PALETTE[6], alpha=0.35, linewidth=0.8)
        norm.plot(*_smooth(steps, values), color=PALETTE[6])
        norm.set(yscale="log", ylabel="Gradient norm")
        norm.spines[["top"]].set_visible(False)
        axis.legend(
            handles=[
                Line2D([], [], color=PALETTE[1], label="learning rate"),
                Line2D([], [], color=PALETTE[6], label="gradient norm"),
            ],
            loc="center right",
        )


def _timing_panel(axis: Any, events: Sequence[Mapping]) -> None:
    for field, color, label in (
        ("step_seconds", PALETTE[2], "optimizer step"),
        ("loader_wait_seconds", PALETTE[3], "wait for the data loader"),
    ):
        steps, values = _series(events, field)
        axis.plot(steps, values, color=color, alpha=0.3, linewidth=0.8)
        axis.plot(*_smooth(steps, values), color=color, label=label)
    axis.set(yscale="log", ylabel="Seconds per step")
    axis.legend(loc="best")


def _window_panel(axis: Any, job: dict) -> None:
    """CIDEr per window of every benchmark of the fit, the source's own solid and the others
    dashed, with a star at the window each benchmark's CIDEr chooses."""
    windows = job["windows"]
    own = job["own_benchmark"]
    chosen = choose_all(windows, job["benchmarks"])
    colors = (PALETTE[4], *OTHER_BENCHMARK_COLORS)
    for name, color in zip(job["benchmarks"], colors, strict=False):
        axis.plot(
            [row["step"] for row in windows],
            [100 * row[SELECTION_METRIC][name] for row in windows],
            color=color,
            marker="o" if name == own else "s",
            markersize=4 if name == own else 3,
            linestyle="-" if name == own else "--",
            label=dataset_label(name),
        )
        choice = chosen[name]
        axis.scatter(
            choice.step,
            100 * choice.CIDEr,
            marker="*",
            s=90 if name == own else 60,
            color=color,
            edgecolor=INK,
            linewidth=0.8,
            zorder=4,
        )
    axis.axhline(100 * chosen[own].CIDEr, color=MUTED, linestyle=":", linewidth=1, zorder=0)
    axis.set(ylabel=f"{SELECTION_METRIC} (x100)")
    axis.legend(loc="best")


def training_curves(events: Sequence[Mapping], job: dict, path: Path | str) -> Path:
    """Four panels of one fit: training loss (log scale, smoothed over the raw steps), learning
    rate with gradient norm, step and loader-wait time (log scale), and the CIDEr of every
    benchmark per window (the source's own solid, the others dashed) with a star at the window
    each benchmark's CIDEr chooses. ``events`` are the records of the fit's
    ``step_events.jsonl``; ``job`` is its ``job.json``."""
    with plot_style():
        figure = new_figure(TWO_COLUMN, 4.8)
        axes = loss, rate, timing, windows = figure.subplots(2, 2).ravel()
        _loss_panel(loss, events)
        _rate_panel(rate, events)
        _timing_panel(timing, events)
        _window_panel(windows, job)
        for axis in axes:
            axis.set_xlabel("Optimizer step")
            style_axis(axis)
        panel_letters(list(axes))
        return save_figure(figure, path)
