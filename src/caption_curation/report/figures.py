"""What the figures of the report share: reading the rows a figure draws, the key below a panel and
the PDF of a figure output.

A figure is a function of the tidy tables of the build context (``BuildContext.tables``) that
returns a ``matplotlib`` ``Figure``; its output turns that into the PDF of the manifest. A row the
figure draws that the table lacks is a ``MissingFigureDataError`` that names the figure, the table
and the row.

Curves and points are named by a key (a legend in a row of axes of its own below the panels), not
by labels in the panels: the curves of the selection analysis all end at the same point (every
ordering captures the whole gain at a budget of 100 percent) and the arm that uses every image once
is a single point, so there is no end that a label could stand at without covering a curve.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..viz.style import figure_pdf, plot_style
from .errors import MissingFigureDataError
from .outputs import BuildContext, Built, Row
from .table_kit import table_of


def rows_of(ctx: BuildContext, figure: str, table: str, what: str, **where: Any) -> list[Row]:
    """The rows of a tidy table whose fields equal ``where``; none is a ``MissingFigureDataError``
    that says ``what`` the figure draws from them."""
    rows = [row for row in table_of(ctx, table) if all(row.get(k) == v for k, v in where.items())]
    if not rows:
        raise MissingFigureDataError(figure, table, f"{what} ({where})")
    return rows


def key_below(
    key: Any,
    handles: Sequence[Any],
    labels: Sequence[str],
    *,
    columns: int | None = None,
    handlelength: float = 1.4,
    handler_map: dict[Any, Any] | None = None,
) -> None:
    """The legend of the handles in the axes ``key`` (switched off, below the panels): ``columns``
    columns (one row by default), handles of ``handlelength`` (drawn by ``handler_map`` where it
    names a handle) and little space between columns."""
    key.axis("off")
    legend = key.legend(
        handles,
        labels,
        loc="upper center",
        ncol=columns or len(handles),
        handlelength=handlelength,
        columnspacing=1.0,
        labelspacing=0.3,
        handler_map=handler_map,
    )
    legend.set_in_layout(False)  # the row of keys has the room the figure gave it


def figure_output(name: str, figure: Any) -> Built:
    """The one file of a figure output: ``figures/<name>.pdf``, vector, in the project's style."""
    with plot_style():
        return Built(files={f"figures/{name}.pdf": figure_pdf(figure)})
