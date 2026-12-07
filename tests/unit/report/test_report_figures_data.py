"""The figures of the gain and the windows (Figures 4 and S1) on the synthetic study: what each
draws against the tidy tables it reads."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.report import figures_gain
from caption_curation.report.errors import BadInputError, MissingFigureDataError
from fakes.report_figure_tools import altered, drawn, rows, without

CAPTIONERS = ("pcmnet", "viecap")


# ---- Figure 4: the gain -------------------------------------------------------------------


def test_the_histogram_draws_the_densities_of_the_selected_and_the_other_captions(
    context,
) -> None:
    figure = figures_gain.gain_figure(context)
    assert len(figure.axes) == 1
    panel = figure.axes[0]
    assert panel.get_xlabel() == r"Alignment gain $g(c)$" and panel.get_ylabel() == "Density"
    tables = {
        name: sorted(rows(context, "gain_hist", set=name), key=lambda r: r["bin_low"])
        for name in ("all", "selected")
    }
    everyone = np.array([r["captions"] for r in tables["all"]], dtype=float)
    chosen = np.array([r["captions"] for r in tables["selected"]], dtype=float)
    width = np.array([r["bin_high"] - r["bin_low"] for r in tables["all"]])
    assert np.all(chosen <= everyone)
    for name, counts in (("selected", chosen), ("not selected", everyone - chosen)):
        values, edges, _ = drawn(panel, f"hist:{name}").get_data()
        np.testing.assert_allclose(values, counts / (counts.sum() * width))  # a density
        np.testing.assert_allclose((values * width).sum(), 1.0)
        np.testing.assert_allclose(edges[:-1], [r["bin_low"] for r in tables["all"]])
        assert edges[-1] == tables["all"][-1]["bin_high"]
    means = {r["set"]: r["mean_gain"] for r in rows(context, "gain_means", profile="coco")}
    assert means.keys() == {"selected", "not_selected"}
    labels = [t.get_text() for t in panel.get_legend().get_texts()]
    assert labels == [  # the share is the budget of the sets; each key entry names its set's mean
        f"Selected 40% (mean {means['selected']:.3f})",
        f"Not selected (mean {means['not_selected']:.3f})",
    ]
    for name, key in (("selected", "selected"), ("not selected", "not_selected")):
        line = drawn(panel, f"mean:{name}")  # a dashed line at the mean, full height
        assert list(line.get_xdata()) == [means[key]] * 2 and line.get_linestyle() == "--"
        assert list(line.get_ydata()) == [0, 1]
    everyone = sorted(rows(context, "gain_hist", set="all"), key=lambda r: r["bin_low"])
    counts = [r["captions"] for r in everyone]
    total = sum(counts)  # the first and the last bin that hold more than 0.1 % of the captions
    first = next(i for i in range(len(counts)) if sum(counts[: i + 1]) > 0.001 * total)
    last = next(i for i in reversed(range(len(counts))) if sum(counts[i:]) > 0.001 * total)
    assert first > 0 and last < len(counts) - 1  # the synthetic bell has tails to leave out
    assert panel.get_xlim() == (everyone[first]["bin_low"], everyone[last]["bin_high"])


def test_the_histogram_is_the_central_part_of_the_captions() -> None:
    edges = np.arange(0, 11) / 10
    thin_tails = np.array([1, 0, 4000, 5000, 5000, 5000, 4000, 4000, 0, 1])
    assert figures_gain._central(edges, thin_tails) == (0.2, 0.8)  # all but 0.1 % each side
    heavy_tails = np.array([1000, 0, 40, 100, 100, 100, 100, 40, 0, 1000])
    assert figures_gain._central(edges, heavy_tails) == (0.0, 1.0)


def test_the_gain_figure_stops_when_the_histogram_is_missing(context) -> None:
    with pytest.raises(MissingFigureDataError) as caught:
        figures_gain.gain_figure(without(context, "gain_hist", profile="coco"))
    assert caught.value.figure == "fig_gain" and caught.value.table == "gain_hist"


def test_a_histogram_with_a_gap_or_without_a_set_is_refused(context) -> None:
    gap = altered(
        context,
        "gain_hist",
        lambda r: {**r, "bin_high": r["bin_high"] + 0.001} if r["bin_low"] == 0.0 else r,
    )
    with pytest.raises(BadInputError, match="gaps"):
        figures_gain.gain_figure(gap)
    with pytest.raises(BadInputError, match="no bins of the set selected"):
        figures_gain.gain_figure(without(context, "gain_hist", set="selected"))
