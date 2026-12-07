"""The analysis figure (``fig_analysis``): the effect of the related images.

The CIDEr of the COCO-trained main captioner on the COCO, Flickr30k and NoCaps tests
against the mean distinct images per retained caption of the arm's training pairs (``pairs``): a
dashed line in a neutral grey through the original pool's two arms (SynC and multi-image pairing
on the original images), one line in the main arm's colour through SynC's argmax on the extended
pool, the two related-image controls and the main arm (filled circles), each at its own x, and
the control arm that keeps the main arm's sampling with one image per caption as a single open
circle at its own x (``results_long``). The figure is a function of the tidy tables
(``analysis_figure``). The distribution of the alignment gain is ``figures_gain``.
"""

from __future__ import annotations

from typing import Any

from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..viz.style import (
    SECONDARY_INK,
    SURFACE,
    TWO_COLUMN,
    dataset_label,
    method_color,
    new_figure,
    panel_letters,
    plot_style,
    style_axis,
)
from .figures import figure_output, key_below, rows_of
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    EXTENDED_POOL,
    MAIN,
    MAIN_CAPTIONER,
    ONE_IMAGE,
    ORIGINAL_POOL,
    TESTS,
)
from .study import Need
from .table_kit import CIDER, POINTS

NAME = "fig_analysis"
HEIGHT = 1.8  # inches: the panels and the row of keys below them
KEY_ROOM = 0.17  # the height of the row of keys below, in parts of the panels' height
RELATED_X = (0.5, 2.55)  # the x axis of the panels, images per caption: room for the labels
RELATED_TICKS = (1.0, 1.5, 2.0)
MARGIN = 0.16  # the y margin of the panels above and below, in parts of the range of their values
MARKER_SIZE = 6.0  # one size for every circle of the panels
CONTROL_EDGE = 1.2  # the edge of the control's open circle, points
DASH = (0, (3.0, 1.8))  # the dashed line of the original pool, in the panels and in the key
KEY_HANDLE = 3.2  # the length of a key's line, in font sizes: long enough for the dashes


def related_arms() -> tuple[str, ...]:
    """The arms of the panels: the original pool (SynC and multi-image pairing on the original
    images), the extended pool by the number of related images (0 to 3), then the control."""
    return (*ORIGINAL_POOL, *EXTENDED_POOL, ONE_IMAGE)


def _cider(ctx: BuildContext, arm: str, test: str) -> float:
    (row,) = rows_of(
        ctx,
        NAME,
        "results_long",
        f"the CIDEr of {arm} on {test}",
        profile=COCO,
        captioner=MAIN_CAPTIONER,
        arm=arm,
        domain=test,
        seed="mean",
        metric=CIDER.native,
    )
    return POINTS * row["value"]


def _images_per_caption(ctx: BuildContext, arm: str) -> float:
    """The mean distinct images per retained caption of the arm's training pairs (the ``Images``
    column of the component table)."""
    (row,) = rows_of(ctx, NAME, "pairs", f"the pairs of {arm}", profile=COCO, arm=arm)
    return row["images_per_caption"]


def _marker() -> dict[str, Any]:
    """A point of the extended pool's line: a filled circle in the main arm's colour."""
    color = method_color(MAIN)
    return {"marker": "o", "ms": MARKER_SIZE, "mfc": color, "mec": color, "mew": 1.0}


def _original_marker() -> dict[str, Any]:
    """A point of the original pool: a filled circle in a neutral dark grey."""
    return {
        "marker": "o",
        "ms": MARKER_SIZE,
        "mfc": SECONDARY_INK,
        "mec": SECONDARY_INK,
        "mew": 1.0,
    }


def _control_marker() -> dict[str, Any]:
    """The control arm: an open circle in ink grey with a white face."""
    return {
        "marker": "o",
        "ms": MARKER_SIZE,
        "mfc": SURFACE,
        "mec": SECONDARY_INK,
        "mew": CONTROL_EDGE,
    }


def _name(axis: Any, text: str, x: float, y: float, *, side: str) -> None:
    """A direct label of a point, inside the axes: ``left`` or ``right`` of it, or ``above`` it."""
    place = {
        "left": {"xytext": (-6, 0), "ha": "right", "va": "center"},
        "right": {"xytext": (7, 0), "ha": "left", "va": "center"},
        "above": {"xytext": (0, 6), "ha": "center", "va": "bottom"},
    }[side]
    axis.annotate(text, (x, y), textcoords="offset points", color=SECONDARY_INK, **place)


def _related_panel(axis: Any, ctx: BuildContext, test: str) -> None:
    """The CIDEr on ``test`` against the images per caption: one line through the four arms and
    the control arm of one image per caption as one point."""
    xs = [_images_per_caption(ctx, arm) for arm in EXTENDED_POOL]
    values = [_cider(ctx, arm, test) for arm in EXTENDED_POOL]
    control = _cider(ctx, ONE_IMAGE, test)
    original_xs = [_images_per_caption(ctx, arm) for arm in ORIGINAL_POOL]
    original = [_cider(ctx, arm, test) for arm in ORIGINAL_POOL]
    axis.plot(original_xs, original, color=SECONDARY_INK, lw=1.1, ls=DASH, zorder=2)
    for arm, x, value in zip(ORIGINAL_POOL, original_xs, original, strict=True):
        line = axis.plot([x], [value], ls="none", zorder=3, **_original_marker())[0]
        line.set_gid(f"point:{test}:{arm}")
    axis.plot(xs, values, color=method_color(MAIN), lw=1.1, zorder=2)
    for arm, x, value in zip(EXTENDED_POOL, xs, values, strict=True):
        line = axis.plot([x], [value], ls="none", zorder=3, **_marker())[0]
        line.set_gid(f"point:{test}:{arm}")
    point = axis.plot(
        [_images_per_caption(ctx, ONE_IMAGE)], [control], ls="none", zorder=4, **_control_marker()
    )[0]
    point.set_gid(f"control:{test}")
    if test == TESTS[0]:  # the direct labels stand in the first panel only
        # SynC on both pools stands at one image per caption: one name between its two points
        _name(axis, "SynC", xs[0], (original[0] + values[0]) / 2, side="left")
        _name(axis, "MultiPair", xs[-1], values[-1], side="above")
        _name(axis, "One-image control", _images_per_caption(ctx, ONE_IMAGE), control, side="right")
    low, high = min(control, *values, *original), max(control, *values, *original)
    margin = MARGIN * (high - low)
    axis.set(xlim=RELATED_X, ylim=(low - margin, high + margin), xticks=RELATED_TICKS)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    axis.set_title(dataset_label(test))
    axis.set(xlabel="Images per caption")
    axis.set_ylabel("CIDEr" if test == TESTS[0] else "")
    style_axis(axis, grid_axis="y")


class _MarkerOnly(HandlerLine2D):
    """A key entry of a lone marker in a handle box as wide as the marker: its label stands as far
    from the marker as the labels of the line entries stand from the end of their line, and the
    entry as far from its neighbour as the others."""

    def legend_artist(self, legend: Any, orig_handle: Any, fontsize: float, handlebox: Any) -> Any:
        handlebox.width = MARKER_SIZE + CONTROL_EDGE  # points, like the handle box
        return super().legend_artist(legend, orig_handle, fontsize, handlebox)


def _related_key() -> tuple[list[Line2D], list[str], dict[Any, Any]]:
    """The key of the panels: the original pool's dashed line, the extended pool's line and the
    control's open circle (in a handle of its own width), and the handler of the circle."""
    color = method_color(MAIN)
    control = Line2D([], [], ls="none", **_control_marker())
    handles = [
        Line2D([], [], color=SECONDARY_INK, lw=1.1, ls=DASH, **_original_marker()),
        Line2D([], [], color=color, lw=1.1, **_marker()),
        control,
    ]
    labels = [
        "Original pool",
        "Extended pool",
        "One-image control",
    ]
    return handles, labels, {control: _MarkerOnly(numpoints=1)}


def analysis_figure(ctx: BuildContext) -> Any:
    """The figure: the three related-image panels in one row, their key below, centred."""
    with plot_style():
        figure = new_figure(TWO_COLUMN, HEIGHT)
        grid = figure.add_gridspec(2, 1, height_ratios=[1, KEY_ROOM])
        top = grid[0].subgridspec(1, len(TESTS))
        panels = [figure.add_subplot(top[0, column]) for column in range(len(TESTS))]
        key = figure.add_subplot(grid[1])
        for axis, test in zip(panels, TESTS, strict=True):
            _related_panel(axis, ctx, test)
        handles, labels, handlers = _related_key()
        key_below(key, handles, labels, handlelength=KEY_HANDLE, handler_map=handlers)
        panel_letters(panels)
    return figure


def _build(ctx: BuildContext) -> Built:
    return figure_output(NAME, analysis_figure(ctx))


OUTPUTS = (
    Output(
        NAME,
        (f"figures/{NAME}.pdf",),
        (Need(COCO, MAIN_CAPTIONER, related_arms(), TESTS, metrics=(CIDER.native,)),),
        (),
        _build,
    ),
)
