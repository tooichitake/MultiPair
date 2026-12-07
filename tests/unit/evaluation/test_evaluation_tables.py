"""The tables and the figure of an arm's evaluation: the fit and selection tables, the seed table
and the window curves."""

from __future__ import annotations

import pandas as pd
import pytest

from caption_curation.evaluation import tables
from caption_curation.viz.evaluation import plot_window_curves
from fakes.figures import assert_png


def test_window_curves_mark_the_chosen_window(tmp_path):
    windows = [{"window": w, "CIDEr": 0.5 + 0.01 * w} for w in range(1, 19)]
    curves = {("sync", 1): windows, ("sync", 2): windows, ("flow", 1): windows[:10]}
    chosen = {("sync", 1): 18, ("flow", 1): 5}
    assert_png(plot_window_curves(curves, tmp_path / "v.png", domain="coco", chosen=chosen))
    assert_png(plot_window_curves(curves, tmp_path / "w.png", domain="nocaps-in", chosen={}))


def test_fit_table_uses_points_and_hours():
    rows = [
        {
            "method": "sync",
            "seed": 1,
            "windows": 5,
            "chosen": {
                "coco": {"window": 3, "step": 30, "CIDEr": 1.1},
                "flickr30k": {"window": 5, "step": 50, "CIDEr": 0.5},
            },
            "pairs": 9,
            "train_seconds": 7200.0,
        }
    ]
    table = tables.fit_table(rows)
    assert table.loc[0, "COCO chosen window"] == 3
    assert table.loc[0, "COCO CIDEr (x100)"] == pytest.approx(110.0)
    assert table.loc[0, "Flickr30k CIDEr (x100)"] == pytest.approx(50.0)
    assert table.loc[0, "Train hours"] == pytest.approx(2.0)


def test_selection_and_seed_tables():
    selection = {
        "metric": "CIDEr",
        "fits": {"7": {"coco": {"window": 3, "step": 30, "CIDEr": 1.1}}},
    }
    assert tables.selection_table(selection).to_dict("records") == [
        {
            "Seed": 7,
            "Benchmark": "COCO",
            "Window": 3,
            "Step": 30,
            "CIDEr (x100)": 110.00000000000001,
        }
    ]
    rows = [
        {
            "arm": "sync",
            "seed": seed,
            "domain": domain,
            "window": window,
            "metric": "CIDEr",
            "value": v,
        }
        for seed, window, shift in (("1", 4, 0.0), ("2", 6, 0.2), ("mean", None, 0.1))
        for domain, v in (("coco", 1.0 + shift), ("nocaps-in", 0.5 + shift))
    ]
    seeds = tables.seed_table(pd.DataFrame(rows), "sync", "coco")
    assert list(seeds.index) == ["1", "2", "mean"] and list(seeds.columns) == ["Window", "CIDEr"]
    assert seeds.loc["2", "CIDEr"] == pytest.approx(120.0)
    assert seeds.loc["2", "Window"] == 6 and pd.isna(seeds.loc["mean", "Window"])
