"""The selection figure on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caption_curation.selection.score import ranking
from caption_curation.viz.selection import plot_selection, prefix_means
from fakes.figures import assert_paper_png


def test_prefix_means_are_running_means_of_the_ranking() -> None:
    values = np.array([1.0, 5.0, 3.0, 2.0])
    order = np.array([1, 2, 3, 0])  # 5, 3, 2, 1
    shares, means = prefix_means(values, order, points=10)
    assert shares[-1] == 1.0 and means[-1] == 2.75
    assert shares.tolist() == [0.25, 0.5, 0.75, 1.0]
    np.testing.assert_allclose(means, [5.0, 4.0, 10 / 3, 2.75])


def test_the_selection_figure_follows_the_paper_standard(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    predicted = rng.normal(0.007, 0.02, size=5_000)
    order = ranking(predicted)
    path = plot_selection(rng.normal(0.006, 0.03, size=1_000), predicted, order, tmp_path / "sel")
    assert_paper_png(path)
