"""One paper-ready figure style, fixed method colors and atomic export.

Figures are built on ``matplotlib.figure.Figure`` objects (no pyplot state), drawn inside
``plot_style()`` and written as vector PDF (``figure_pdf``, the paper's figures, written by the
report) or as PNG (``save_figure``, the diagnostic pictures of the stage notebooks). A method keeps
its color in every figure (color follows the entity, never its rank); text stays in ink colors.

The standard of every figure: no title and no explanatory sentence in the picture (a paper puts
them in its caption), at most a short header per panel (a column, a domain, a metric) and the
panel letters ``(a)``, ``(b)`` of ``panel_letters``; axis labels with units; 8 pt Times
text (TeX Gyre Termes, the body font of the IEEE Transactions template) for a 7.16 in wide
(two-column) or 3.5 in wide (one-column) figure. What the caption should say belongs
to the paper's caption, not to the code (the paper's figures are redrawn from the stored data).
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from ..benchmarks import benchmark_spec
from ..registry import method_title
from ..utils.io import atomic_write
from .fonts import FAMILY, register_fonts

TWO_COLUMN = 7.16  # figure widths in inches: the IEEE two-column and one-column widths
ONE_COLUMN = 3.5
TEXT_SIZE = 8  # points: every text of a plot, the size of figure text at the IEEE column widths

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#8a8983"
SURFACE = "#ffffff"
# Categorical slots in fixed order (validated for colour-vision deficiency on adjacent pairs).
# Slot 7 is a dark maroon: a bright red sits too close to the orange of slot 1 (CIELAB distance 22,
# 11 for a tritan viewer) while the maroon differs from every other slot in lightness.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#7a1f2b")


@dataclass(frozen=True)
class MethodStyle:
    """The colour and line style of an arm; its name in a figure or table is the registry title
    (``registry.method_title``), so a rename is made in one place."""

    name: str
    color: str
    linestyle: str = "-"


# Colours of the arms beyond the eight palette slots, distinct from them and from the muted grey.
EXTRA_COLORS = ("#0b7285", "#c2255c", "#3d3d8f", "#c9a66b")

# Every registered method has its own colour (the palette slots, the muted grey of the untouched
# pool and extra colours); the line style is the second cue that keeps the core arms apart in
# greyscale (SynC dashed, PCM-Net dotted, the main arm solid). The main arm takes the green
# slot, the arm without renders the amber one. An arm added to ``registry.METHODS`` gets its entry
# here (an unregistered name falls back to a colour derived from the name).
METHOD_STYLES = (  # the methods of registry.METHODS, in their order
    MethodStyle("pcmnet", MUTED, ":"),
    MethodStyle("sync", PALETTE[0], "--"),
    MethodStyle("flow", PALETTE[1]),
    MethodStyle("repair", PALETTE[2]),
    MethodStyle("repair_no_render", PALETTE[3], "--"),
    MethodStyle("repair_argmax", PALETTE[7], "--"),
    MethodStyle("repair_no_reuse", EXTRA_COLORS[0], "-."),
    MethodStyle("repair_random", PALETTE[4], ":"),
    MethodStyle("repair_all", EXTRA_COLORS[2], "-."),
    MethodStyle("repair_sd14", EXTRA_COLORS[1], ":"),
    MethodStyle("repair_related1", PALETTE[6], ":"),
    MethodStyle("repair_related2", PALETTE[5], "-."),
    MethodStyle("repair_one_image", EXTRA_COLORS[3], "--"),
)
_STYLES = {style.name: style for style in METHOD_STYLES}


def method_style(name: str) -> MethodStyle:
    """Registered style of a method; an unknown name gets a stable color derived from the name,
    never one picked by position."""
    if name in _STYLES:
        return _STYLES[name]
    slot = int(sha256(name.encode()).hexdigest()[:8], 16) % len(PALETTE)
    return MethodStyle(name, PALETTE[slot])


def method_label(name: str) -> str:
    """The arm's display name: the registry title ("MultiPair", "SynC"); an unregistered name shows
    with spaces in place of underscores."""
    return method_title(name)


def dataset_label(name: str) -> str:
    """The display name of a benchmark in a figure or table ("COCO", "Flickr30k")."""
    return benchmark_spec(name).title


def method_color(name: str) -> str:
    return method_style(name).color


def method_linestyle(name: str) -> str:
    return method_style(name).linestyle


RC_PARAMS: dict[str, Any] = {
    "font.family": FAMILY,
    "font.size": TEXT_SIZE,
    "mathtext.fontset": "custom",
    "mathtext.rm": FAMILY,
    "mathtext.it": f"{FAMILY}:italic",
    "mathtext.bf": f"{FAMILY}:bold",
    "mathtext.bfit": f"{FAMILY}:italic:bold",
    "mathtext.cal": FAMILY,  # every math face is Termes: no lookup of another family
    "mathtext.sf": FAMILY,
    "mathtext.tt": FAMILY,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": TEXT_SIZE,
    "axes.titleweight": "normal",
    "axes.titlepad": 4,
    "axes.labelsize": TEXT_SIZE,
    "figure.labelsize": TEXT_SIZE,  # supxlabel: the same size as an axis label
    "axes.labelpad": 3,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "figure.dpi": 150,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "xtick.labelsize": TEXT_SIZE,
    "ytick.labelsize": TEXT_SIZE,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "legend.frameon": False,
    "legend.fontsize": TEXT_SIZE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,  # TrueType: the fonts are embedded and the text stays selectable
}


@contextmanager
def plot_style() -> Iterator[None]:
    """Scope the project style (Times text) to the figures drawn inside the block."""
    import matplotlib as mpl

    register_fonts()
    with mpl.rc_context(RC_PARAMS):
        yield


def style_axis(axis: Any, *, grid_axis: str | None = "y") -> Any:
    """Quiet guides: no top/right spines, a hairline grid along ``grid_axis``."""
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(False)
    if grid_axis is not None:
        axis.grid(True, axis=grid_axis, color=GRID, linewidth=0.5)
    return axis


def new_figure(width: float, height: float) -> Any:
    """A pyplot-free figure with constrained layout (safe in workers and notebooks); ``width`` is
    ``TWO_COLUMN`` or ``ONE_COLUMN`` inches."""
    from matplotlib.figure import Figure

    return Figure(figsize=(width, height), layout="constrained")


def panel_letters(axes: Any, *, offset: tuple[float, float] = (-0.02, 1.04)) -> None:
    """Bold ``(a)``, ``(b)``, ... above the upper left corner of every visible panel, in order."""
    for letter, axis in zip("abcdefghijkl", [a for a in axes if a.get_visible()], strict=False):
        axis.text(
            *offset,
            f"({letter})",
            transform=axis.transAxes,
            fontsize=TEXT_SIZE,
            fontweight="bold",
            ha="right",
            va="bottom",
            color=INK,
        )


def figure_png(figure: Any) -> bytes:
    """``figure`` as PNG bytes: 300 dpi, a tight box with a 0.05 in pad."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    return buffer.getvalue()


def figure_pdf(figure: Any) -> bytes:
    """``figure`` as vector PDF bytes, the paper's format: a tight box with a 0.05 in pad, every
    font embedded as TrueType, and no creation date or producer, so equal figures are equal
    bytes."""
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "Producer": None},
    )
    return buffer.getvalue()


def save_figure(figure: Any, path: Path | str) -> Path:
    """Write ``figure`` as PNG at ``path`` (suffix forced to .png) atomically; returns the path.
    The diagnostic pictures of the stage notebooks are PNG; the paper's figures are PDF
    (``figure_pdf``, written by the report)."""
    return atomic_write(Path(path).with_suffix(".png"), figure_png(figure))


def show(path: Path | str) -> None:
    """Display a written PNG figure, or a CSV table as a DataFrame, in the running notebook."""
    from IPython.display import Image, display

    path = Path(path)
    if path.suffix == ".csv":
        import pandas as pd

        display(pd.read_csv(path))
    else:
        display(Image(filename=str(path)))


# --------------------------------------------------------------------------------------------------
# Number display for notebook tables
# --------------------------------------------------------------------------------------------------


def display_number(value: float | int | None) -> str:
    """A table cell: integers with thousands separators, large floats rounded to integers, other
    floats with four significant digits, missing values as a dash."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return f"{int(value):,}"
    return f"{float(value):,.0f}" if abs(value) >= 1000 else f"{float(value):.4g}"
