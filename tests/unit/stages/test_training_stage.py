"""Stage 05: the fit row and the tables, the splits and pairs a fit needs, and the windows the stage
records and chooses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caption_curation.context import RunContext
from caption_curation.metrics.coco import CaptionScores
from caption_curation.stages import fit_inputs, training_tables
from caption_curation.stages import training as training_stage
from caption_curation.stages.captioner_pcmnet import PcmnetStage
from caption_curation.training import pcmnet_kit as pcmnet_kit_module
from caption_curation.utils.io import read_json, write_json
from fakes.benchmark_files import prepared_context
from fakes.fits import write_training_logs
from fakes.pcmnet_stage import fake_decode, tiny_cpu_config, tiny_kit


def test_the_fit_row_and_tables_carry_the_window_each_benchmark_chose(tmp_path):
    job = write_training_logs(tmp_path, extra=True)
    row = training_tables.fit_row(tmp_path, job)
    # the own benchmark peaks in the last window, Flickr30k in the middle one
    assert row["chosen"] == {
        "coco": {"window": 3, "step": 30, "CIDEr": pytest.approx(0.8)},
        "flickr30k": {"window": 2, "step": 20, "CIDEr": 0.45},
    }
    assert row["window_seconds"] == pytest.approx(20.0)
    table = training_tables.fit_table({"fit_rows": [row]})
    assert table.loc[0, "COCO chosen window (CIDEr x100)"] == "3 (80.00)"
    assert table.loc[0, "Flickr30k chosen window (CIDEr x100)"] == "2 (45.00)"
    assert table.loc[0, "Seconds per window"] == pytest.approx(20.0)
    windows = training_tables.window_table(job)
    assert list(windows.columns) == ["window", "step", "domain", "CIDEr_x100", "chosen"]
    assert windows["domain"].tolist() == ["coco", "flickr30k"] * 3  # one row per window and domain
    assert windows.loc[windows["domain"] == "coco", "CIDEr_x100"].tolist() == pytest.approx(
        [60.0, 70.0, 80.0]
    )
    assert windows.loc[windows["domain"] == "flickr30k", "CIDEr_x100"].tolist() == pytest.approx(
        [30, 45, 40]
    )
    assert windows["chosen"].tolist() == [False, False, False, True, True, False]


def test_the_subsets_of_a_benchmark_are_read_at_the_window_of_their_benchmark():
    job = {
        "benchmarks": ["coco", "nocaps"],
        "windows": [
            {"window": 1, "step": 5, "CIDEr": {"coco": 0.5, "nocaps": 0.4, "nocaps-in": 0.9}},
            {"window": 2, "step": 10, "CIDEr": {"coco": 0.6, "nocaps": 0.3, "nocaps-in": 0.1}},
        ],
    }
    windows = training_tables.window_table(job)
    flagged = windows[windows["chosen"]]
    assert list(zip(flagged["window"], flagged["domain"], strict=True)) == [
        (1, "nocaps"),
        (1, "nocaps-in"),  # the subset follows NoCaps to window 1 although it is lower there
        (2, "coco"),
    ]


def test_a_profile_with_one_benchmark_has_one_column_of_chosen_windows(tmp_path):
    job = write_training_logs(tmp_path)
    row = training_tables.fit_row(tmp_path, job)
    assert list(row["chosen"]) == ["coco"]
    assert list(training_tables.fit_table({"fit_rows": [row]}).columns) == [
        "Seed",
        "Steps",
        "Windows",
        "COCO chosen window (CIDEr x100)",
        "Train hours",
        "Seconds per window",
        "Peak memory (GiB)",
    ]


def test_fit_row_and_tables(tmp_path):
    job = write_training_logs(tmp_path)
    row = training_tables.fit_row(tmp_path, job)
    assert row["window_seconds"] == pytest.approx(20.0)
    assert row["peak_memory_bytes"] == 3 * 2**30 and row["best_window"] == 3
    summary = {
        "budget": {"batch_size": 8, "windows": 3, "steps_per_window": 13, "total_steps": 40},
        "pairs": 100,
        "fit_rows": [row],
    }
    table = training_tables.fit_table(summary)
    assert table.loc[0, "COCO chosen window (CIDEr x100)"] == "3 (80.00)"
    assert table.loc[0, "Train hours"] == pytest.approx(2.0)
    assert table.loc[0, "Peak memory (GiB)"] == pytest.approx(3.0)
    budget = training_tables.budget_table(summary)
    assert isinstance(budget, pd.DataFrame) and budget.loc[0, "Total steps"] == 40
    assert budget.loc[0, "Passes over the pairs"] == 2.5


def test_an_arm_without_pairs_is_refused_before_any_fit_is_built(tmp_path):
    import numpy as np

    from caption_curation.data.pairs import Pairs
    from caption_curation.stages import layout
    from caption_curation.utils.integrity import IntegrityError

    ctx = prepared_context(tmp_path)
    empty = Pairs(
        np.zeros(0, np.int32),
        np.zeros(0, np.int64),
        np.zeros(0, np.int16),
        np.zeros(0, np.float32),
        np.zeros(0, np.int8),
    )
    write_json(ctx.stage_directory("features_assignment") / "receipt.json", {"status": "complete"})
    empty.save(layout.pairs_path(ctx, "sync"))
    with pytest.raises(IntegrityError, match=r"The arm sync has no pair to train on"):
        fit_inputs.load_pairs(ctx, "sync")
    with pytest.raises(IntegrityError, match="no pair to train on"):  # the budget reference too
        fit_inputs.fit_budget(ctx, ctx.config.pcmnet)


def test_another_benchmark_is_recorded_but_never_selects_the_weights_kept_as_best(
    tmp_path, monkeypatch
):
    """The own benchmark peaks in window 1, the other one in window 2: the best weights are
    window 1's, and the CIDEr of both benchmarks of both windows is in the window summaries and the
    job record."""
    own, extra = iter([0.9, 0.5]), iter([0.1, 0.8])

    def scorer(values):
        return lambda predictions, refs: CaptionScores(
            list(predictions), {"CIDEr": next(values)}, {"CIDEr": np.ones(2)}
        )

    kit = tiny_kit(tmp_path, own=scorer(own), extra=scorer(extra))
    monkeypatch.setattr(PcmnetStage, "fit_kit", lambda self, ctx, method, prepared: kit)
    monkeypatch.setattr(pcmnet_kit_module, "decode_pcmnet", fake_decode)
    ctx = RunContext(tmp_path, tiny_cpu_config(), "training", "sync")
    summary = training_stage.run(ctx)
    fit = ctx.output / "seed_3"
    job = read_json(fit / "job.json")
    assert job["best"]["window"] == 1 and read_json(fit / "best.json")["window"] == 1
    assert [row["CIDEr"]["coco"] for row in job["windows"]] == [0.9, 0.5]
    assert [row["CIDEr"]["flickr30k"] for row in job["windows"]] == [0.1, 0.8]
    table = training_tables.window_table(job)
    assert list(table.columns) == ["window", "step", "domain", "CIDEr_x100", "chosen"]
    assert list(zip(table["window"], table["domain"], table["chosen"], strict=True)) == [
        (1, "coco", True),
        (1, "flickr30k", False),
        (2, "coco", False),
        (2, "flickr30k", True),
    ]
    assert (fit / "window_scores.csv").is_file()
    shown = training_tables.fit_table(summary)
    assert shown.loc[0, "COCO chosen window (CIDEr x100)"] == "1 (90.00)"
    assert shown.loc[0, "Flickr30k chosen window (CIDEr x100)"] == "2 (80.00)"
