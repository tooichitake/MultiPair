"""The analysis figure and the PDF of the figures on the synthetic study: what the figure draws
against the tidy tables it reads (the arrays are read back from the ``Figure`` before it is
saved), the PDF a figure output writes (one page, the registered size, fonts embedded, not
blank, the same bytes twice), the errors of
a table that lacks a row a figure draws and the smoke list of the figures a study cannot build."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.registry import MAIN_METHOD
from caption_curation.report import (
    figures_analysis,
    figures_gain,
)
from caption_curation.report.build import build_report
from caption_curation.report.errors import MissingFigureDataError
from caption_curation.report.manifest import OUTPUTS
from caption_curation.viz.style import (
    ONE_COLUMN,
    TWO_COLUMN,
    dataset_label,
    method_color,
)
from fakes.figures import assert_paper_pdf, pdf_size
from fakes.report_figure_tools import drawn, rows, without
from fakes.report_tree import SourceSpec

FULL = "repair_all"


# ---- Figure 3: the analysis ---------------------------------------------------------------------

RELATED = ("repair_argmax", "repair_related1", "repair_related2", "repair")  # 0 to 3 images
ORIGINAL = ("sync", "repair_no_render")  # the original pool
CONTROL = "repair_one_image"
TESTS = ("coco", "flickr30k", "nocaps")


def cider(context, arm: str, test: str) -> float:
    (reading,) = rows(
        context,
        "results_long",
        profile="coco",
        captioner="pcmnet",
        arm=arm,
        domain=test,
        seed="mean",
        metric="CIDEr",
    )
    return 100 * reading["value"]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_the_panels_draw_two_lines_through_two_and_four_arms_and_one_control_point(
    context, position: int
) -> None:
    assert figures_analysis.related_arms() == (*ORIGINAL, *RELATED, CONTROL)
    test = TESTS[position]
    panel = figures_analysis.analysis_figure(context).axes[position]
    assert panel.get_title() == dataset_label(test)
    assert panel.get_xlabel() == "Images per caption"
    assert panel.get_ylabel() == ("CIDEr" if position == 0 else "")
    assert list(panel.get_xticks()) == [1.0, 1.5, 2.0] and panel.get_xlim() == (0.5, 2.55)
    names = (
        ["SynC", "MultiPair", "One-image control"] if position == 0 else []
    )  # the direct labels: panel (a)
    assert sorted(t.get_text() for t in panel.texts if t.get_text()) == sorted(
        ["(" + "abc"[position] + ")", *names]
    )
    xs = []
    for arm in RELATED:
        (pairs,) = rows(context, "pairs", profile="coco", arm=arm)
        shape = drawn(panel, f"point:{test}:{arm}")
        assert shape.get_xdata()[0] == pytest.approx(pairs["images_per_caption"])
        assert shape.get_ydata()[0] == pytest.approx(cider(context, arm, test))
        assert shape.get_markeredgecolor() == method_color(MAIN_METHOD)
        assert shape.get_marker() == "o" and shape.get_markersize() == 6.0
        xs.append(shape.get_xdata()[0])
    grey = []
    for arm in ORIGINAL:  # the original pool: the same circle in a neutral grey
        (pairs,) = rows(context, "pairs", profile="coco", arm=arm)
        shape = drawn(panel, f"point:{test}:{arm}")
        assert shape.get_xdata()[0] == pytest.approx(pairs["images_per_caption"])
        assert shape.get_ydata()[0] == pytest.approx(cider(context, arm, test))
        assert shape.get_marker() == "o" and shape.get_markersize() == 6.0
        assert shape.get_markeredgecolor() != method_color(MAIN_METHOD)
        grey.append(shape.get_xdata()[0])
    dashed = [a for a in panel.get_lines() if a.get_linestyle() == "--"]
    assert len(dashed) == 1 and list(dashed[0].get_xdata()) == grey and grey[0] == 1.0
    (line,) = [a for a in panel.get_lines() if not (a.get_gid() or "") and len(a.get_xdata()) == 4]
    assert list(line.get_xdata()) == xs and line.get_color() == method_color(MAIN_METHOD)
    control = drawn(panel, f"control:{test}")  # one open circle, same size, above the line
    (pairs,) = rows(context, "pairs", profile="coco", arm=CONTROL)
    assert control.get_marker() == "o" and control.get_markerfacecolor() == "#ffffff"
    assert control.get_markersize() == 6.0
    assert list(control.get_xdata()) == [pytest.approx(pairs["images_per_caption"])]
    level = cider(context, CONTROL, test)
    assert list(control.get_ydata()) == [pytest.approx(level)]
    assert control.get_zorder() > line.get_zorder()
    values = [cider(context, arm, test) for arm in (*ORIGINAL, *RELATED)]
    low, high = panel.get_ylim()
    assert low < min(level, *values) and max(level, *values) < high  # a margin around everything


def test_the_figure_has_three_panels_in_a_row_and_one_key_below(context) -> None:
    figure = figures_analysis.analysis_figure(context)
    panels, keys = figure.axes[:3], figure.axes[3:]
    assert len(panels) == 3 and [p.get_title() for p in panels] == ["COCO", "Flickr30k", "NoCaps"]
    assert len({round(panel.get_position().y0, 3) for panel in panels}) == 1
    assert all(panel.get_legend() is None for panel in panels)
    assert len(keys) == 1 and keys[0].get_position().y1 < panels[0].get_position().y0
    assert [t.get_text() for t in keys[0].get_legend().get_texts()] == [
        "Original pool",
        "Extended pool",
        "One-image control",
    ]
    line, _, circle = keys[0].get_legend().legend_handles
    # the open circle stands in a handle box as wide as itself, next to its label like a line's end
    assert 3 * max(circle.get_xdata()) < max(line.get_xdata())


@pytest.mark.parametrize(
    ("table", "gone", "named"),
    [
        ("results_long", {"arm": "repair_argmax", "domain": "nocaps"}, "repair_argmax"),
        ("results_long", {"arm": "repair_one_image", "domain": "coco"}, "repair_one_image"),
    ],
)
def test_a_figure_stops_when_a_table_lacks_a_row_it_draws(context, table, gone, named) -> None:
    with pytest.raises(MissingFigureDataError) as caught:
        figures_analysis.analysis_figure(without(context, table, **gone))
    message = str(caught.value)
    assert "fig_analysis" in message and table in message and named in message
    assert caught.value.figure == "fig_analysis" and caught.value.table == table


# ---- the PDF of an output -----------------------------------------------------------------------

REGISTERED = {  # the registered width (inches) and the range of the height of each figure
    "fig_analysis": (TWO_COLUMN, (figures_analysis.HEIGHT * 0.7, figures_analysis.HEIGHT)),
    "fig_gain": (ONE_COLUMN, (figures_gain.HEIGHT * 0.7, figures_gain.HEIGHT)),
}


@pytest.mark.parametrize("name", sorted(REGISTERED))
def test_a_figure_output_is_a_vector_pdf_of_the_registered_size_that_is_not_blank(
    built: Path, name: str
) -> None:
    path = assert_paper_pdf(built / "figures" / f"{name}.pdf")
    width, (low, high) = REGISTERED[name]
    drawn_width, drawn_height = pdf_size(path)
    assert 0.85 * width <= drawn_width <= width + 0.15
    assert low <= drawn_height <= high + 0.11
    assert path.stat().st_size > 9_000  # an empty page with axes is about 6 kB


def test_every_figure_output_writes_the_file_its_name_says_and_reads_no_record() -> None:
    figures = [
        output
        for output in OUTPUTS
        if output.name.startswith("fig_") and output.files[0].endswith(".pdf")
    ]
    assert [output.name for output in figures] == [
        "fig_analysis",
        "fig_gain",
    ]
    for output in figures:
        assert output.files == (f"figures/{output.name}.pdf",) and output.reads == ()


def test_a_figure_is_the_same_pdf_twice(context) -> None:
    output = next(o for o in OUTPUTS if o.name == "fig_analysis")
    assert output.builder(context).files == output.builder(context).files


# ---- the smoke list -----------------------------------------------------------------------------


def test_a_smoke_report_lists_the_figures_its_study_cannot_draw(fresh) -> None:
    spec = {
        "coco": SourceSpec(
            "coco",
            {"pcmnet": ("sync", "pcmnet", MAIN_METHOD)},
            audit_arms=("sync", "pcmnet", MAIN_METHOD),
        )
    }
    root, study, inputs = fresh(spec)
    manifest = build_report(study, inputs, root / "out")
    missing = manifest["not_built"]["outputs"]
    assert "the arm repair_argmax of coco/pcmnet" in missing["fig_analysis"]
    assert "the arm repair_argmax of coco/pcmnet" in missing["fig_analysis"]
    assert not (root / "out/figures/fig_analysis.pdf").exists()
