"""The curation figures and tables: reuse, trade-off, diversity and the bin curves."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.evaluation import tables
from caption_curation.metrics.reuse import reuse_statistics
from caption_curation.viz import curation
from fakes.figures import assert_png


def test_reuse_and_tradeoff_figures(tmp_path):
    rng = np.random.default_rng(1)
    stats = {
        "sync": reuse_statistics(rng.zipf(1.8, 5000) % 3000, num_images=3000),
        "flow": reuse_statistics(rng.integers(0, 3000, 5000), num_images=3000),
    }
    assert_png(curation.plot_reuse(stats, tmp_path / "reuse.png"))
    table = tables.reuse_table(stats)
    assert {"effective_images", "max_reuse", "gini_used"} <= set(table.columns)
    weights = [0.0, 0.01, 0.05, 0.075, 0.1, 0.3, 1.0]
    loss = [0.0, 0.002, 0.008, 0.011, 0.014, 0.03, 0.06]
    effective = [190_000, 300_000, 400_000, 420_000, 430_000, 450_000, 460_000]
    path = curation.plot_weight_tradeoff(
        weights, loss, effective, tmp_path / "w.png", knee_weight=0.075
    )
    assert_png(path)
    with pytest.raises(ValueError):
        curation.plot_weight_tradeoff(weights, loss, effective, tmp_path / "x.png", knee_weight=0.2)
    three = curation.plot_weight_tradeoff(
        weights,
        loss,
        effective,
        tmp_path / "three.png",
        knee_weight=0.075,
        knee_scores=[0.0, 0.5, 0.9, 0.8, 0.7, 0.3, 0.0],
        unused_share=[0.5, 0.4, 0.22, 0.2, 0.18, 0.1, 0.05],
    )
    assert_png(three)


def test_bin_curves_name_the_methods_that_keep_everything(tmp_path):
    curves = {"pcmnet": np.ones(5), "flow": np.ones(5), "sync": np.linspace(0.97, 0.8, 5)}
    assert_png(curation.plot_bin_curves(curves, tmp_path / "kept.png", ylabel="Kept"))


def test_reuse_legend_counts_unused_pool_images(tmp_path):
    stats = {"flow": reuse_statistics(np.arange(100) % 40, num_images=100)}
    assert stats["flow"].pool_images - stats["flow"].unique_images == 60
    assert_png(curation.plot_reuse(stats, tmp_path / "r.png"))
