"""Stage 06 without models: the readings of an arm from its fits' stored predictions, their resume
and the integrity check; an arm's stage reads no other arm."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caption_curation import context
from caption_curation.context import RunContext
from caption_curation.stages import evaluation as stage
from caption_curation.stages import layout
from caption_curation.utils.integrity import IntegrityError, WarningLog, sha256_file
from caption_curation.utils.io import read_json, read_jsonl, write_jsonl
from fakes.evaluation import FULL, run_arm
from fakes.fits import arm_ctx, caption, write_fit
from fakes.paths import REPOSITORY, digests, load_tool

pytestmark = pytest.mark.usefixtures("small_figures")


def test_an_arm_is_read_from_the_stored_predictions_of_its_chosen_windows(tmp_path, staged):
    ctx, summary = run_arm(tmp_path, "sync", cider={"coco": (0.6, 0.5)})
    # six domains scored, extended metrics for the three benchmarks (a subset has none)
    assert (staged.score, staged.extended) == (6, 3)
    assert summary["domains"] == FULL and summary["windows"] == 2
    assert summary["readings"] == {"rows": 24, "metrics": ["Bleu_4", "CIDEr"]}
    assert read_json(ctx.output / "summary.json")["arm"] == "sync"
    # COCO is read at window 1, Flickr30k at window 2 (the benchmarks choose their own windows)
    readings = pd.read_csv(ctx.output / "readings.csv")
    assert list(readings.columns) == (
        ["arm", "captioner", "seed", "domain", "window", "step", "metric", "value"]
    )
    cider = readings[readings["metric"] == "CIDEr"].set_index(["domain", "seed"])
    assert cider.loc[("coco", "1234"), "window"] == 1 and cider.loc[("coco", "1234"), "step"] == 5
    assert cider.loc[("flickr30k", "1234"), "window"] == 2
    assert cider.loc[("nocaps-in", "1234"), "window"] == 2  # the subsets follow their benchmark
    assert cider.loc[("coco", "1234"), "value"] == 0.6
    assert pd.isna(cider.loc[("coco", "mean"), "window"])  # the mean has no window of its own
    assert cider.loc[("coco", "mean"), "value"] == 0.6  # one seed: the mean is the reading
    # the record of a reading: the window and the predictions it was computed from
    reading = layout.reading_dir(ctx.output, 1234, "nocaps-in")
    stored = layout.window_benchmark_dir(layout.fit_dir(ctx, "sync", 1234), 2, "nocaps")
    window = read_json(reading / "window.json")
    assert window == {
        "benchmark": "nocaps",
        "domain": "nocaps-in",
        "window": 2,
        "step": 10,
        "predictions": str((stored / "predictions.jsonl").relative_to(ctx.root)),
        "predictions_sha256": sha256_file(stored / "predictions.jsonl"),
    }
    assert (reading / "scores/corpus.json").is_file() and not (reading / "extended.json").exists()
    assert (layout.reading_dir(ctx.output, 1234, "nocaps") / "extended.json").is_file()
    # a subset is scored as a corpus of its own images
    assert len(read_json(reading / "scores/corpus.json")["image_ids"]) == 4
    assert not (layout.fit_dir(ctx, "sync", 1234) / "checkpoints").exists()  # nothing loaded


def test_a_rerun_computes_nothing_again(tmp_path, staged):
    ctx, _ = run_arm(tmp_path, "sync")
    before = digests(ctx.output)
    again = stage.run(ctx)
    assert (staged.score, staged.extended) == (6, 3)
    assert again["readings"]["rows"] == 24
    assert {name: d for name, d in digests(ctx.output).items() if name.startswith("seed_")} == {
        name: d for name, d in before.items() if name.startswith("seed_")
    }


def test_a_resumed_stage_computes_only_the_missing_part(tmp_path, staged):
    ctx, _ = run_arm(tmp_path, "sync")
    coco = layout.reading_dir(ctx.output, 1234, "coco")
    saved = (coco / "extended.json").read_text()
    (coco / "extended.json").unlink()  # a stop between the scores and the extended metrics
    (layout.reading_dir(ctx.output, 1234, "flickr30k") / "scores/corpus.json").unlink()
    stage.run(ctx)
    assert (staged.score, staged.extended) == (6 + 1, 3 + 1)  # Flickr30k keeps its extended
    assert (coco / "extended.json").read_text() == saved


def test_predictions_that_do_not_reproduce_the_stored_cider_stop_the_stage(tmp_path, staged):
    ctx, _ = run_arm(tmp_path, "sync")
    path = layout.window_benchmark_dir(layout.fit_dir(ctx, "sync", 1234), 2, "coco")
    rows = list(read_jsonl(path / "predictions.jsonl"))
    rows[0]["caption"] = caption("sync", 0.9, 0)  # a doctored caption
    write_jsonl(path / "predictions.jsonl", rows)
    with pytest.raises(IntegrityError, match=r"CIDEr of sync:1234 on coco at window 2") as error:
        stage.run(ctx)
    assert "doctored" in str(error.value.repair)


def test_a_missing_prediction_file_names_the_fit_the_window_and_the_domain(tmp_path, staged):
    ctx = arm_ctx(tmp_path, "sync")
    directory = write_fit(ctx, "sync", 1234)
    path = layout.window_benchmark_dir(directory, 2, "flickr30k") / "predictions.jsonl"
    path.unlink()
    ctx._write_start_receipt({}, {})
    with pytest.raises(IntegrityError, match=r"sync:1234 for flickr30k at window 2.*missing"):
        stage.run(ctx)


def test_a_stored_cider_that_is_not_reproduced_may_come_from_another_scorer_environment(
    tmp_path, staged
):
    ctx, _ = run_arm(tmp_path, "sync")
    path = layout.window_benchmark_dir(layout.fit_dir(ctx, "sync", 1234), 2, "coco")
    rows = list(read_jsonl(path / "predictions.jsonl"))
    rows[0]["caption"] = caption("sync", 0.9, 0)
    write_jsonl(path / "predictions.jsonl", rows)
    with pytest.raises(IntegrityError) as error:
        stage.run(ctx)
    for cause in ("doctored", "pycocoevalcap", "Java", "PTB tokenizer"):
        assert cause in str(error.value.repair)


def test_a_metric_list_without_the_selection_metric_cannot_be_checked(tmp_path, staged):
    ctx = arm_ctx(tmp_path, "sync", metrics=("Bleu_4",))
    write_fit(ctx, "sync", 1234)
    with pytest.raises(IntegrityError, match="must contain CIDEr") as error:
        stage.run(ctx)
    assert "None from its stored predictions" in str(error.value)


def test_changed_predictions_that_keep_the_scores_are_read_again_with_a_warning(tmp_path, staged):
    ctx, _ = run_arm(tmp_path, "sync")
    WarningLog.bind(ctx.output / "warnings.jsonl")
    try:
        path = layout.window_benchmark_dir(layout.fit_dir(ctx, "sync", 1234), 2, "nocaps")
        rows = list(read_jsonl(path / "predictions.jsonl"))
        rows[0]["log_probability"] = -9.0  # not part of the score; the file differs
        write_jsonl(path / "predictions.jsonl", rows)
        stage.run(ctx)
    finally:
        WarningLog.bind(None)
    # the benchmark and its three subsets are scored again, nothing else
    assert staged.score == 6 + 4
    warned = [row for row in read_jsonl(ctx.output / "warnings.jsonl") if row["kind"] == "reading"]
    assert len(warned) == 4
    window = read_json(layout.reading_dir(ctx.output, 1234, "nocaps-out") / "window.json")
    assert window["predictions_sha256"] == sha256_file(path / "predictions.jsonl")


def test_an_incomplete_prediction_file_is_refused(tmp_path, staged):
    ctx = arm_ctx(tmp_path, "sync")
    write_fit(ctx, "sync", 1234)
    path = layout.window_benchmark_dir(layout.fit_dir(ctx, "sync", 1234), 2, "flickr30k")
    write_jsonl(path / "predictions.jsonl", list(read_jsonl(path / "predictions.jsonl"))[:-1])
    ctx._write_start_receipt({}, {})
    with pytest.raises(IntegrityError, match="one prediction for every image of flickr30k"):
        stage.run(ctx)


def test_the_readings_of_three_seeds_are_their_per_seed_values_and_the_mean(tmp_path, staged):
    ctx = arm_ctx(tmp_path, "sync", seeds=(1234, 1235, 1236))
    for seed in (1234, 1235, 1236):
        write_fit(ctx, "sync", seed, cider={"coco": (0.4, 0.5 + (seed - 1233) / 10)})
    ctx._write_start_receipt({}, {})
    stage.run(ctx)
    readings = pd.read_csv(ctx.output / "readings.csv")
    cider = readings[(readings["metric"] == "CIDEr") & (readings["domain"] == "coco")]
    by_seed = cider.set_index("seed")["value"]
    assert by_seed[["1234", "1235", "1236"]].tolist() == pytest.approx([0.6, 0.7, 0.8])
    assert by_seed["mean"] == pytest.approx(0.7)
    assert cider["window"].dropna().astype(int).tolist() == [2, 2, 2]


# --------------------------------------------------------------------------------------------------
# One arm at a time
# --------------------------------------------------------------------------------------------------


def test_an_arm_is_read_without_any_other_arm_and_leaves_the_others_files_alone(tmp_path, staged):
    flow, _ = run_arm(tmp_path, "flow")
    untouched = digests(flow.output)
    sync, _ = run_arm(tmp_path, "sync")
    assert digests(flow.output) == untouched  # a later arm does not touch an earlier one
    # the stage directory of the captioner holds the arms and nothing written across them
    assert sorted(path.name for path in flow.output.parent.iterdir()) == ["flow", "sync"]
    assert sync.output.parent == flow.output.parent


def test_a_failed_rerun_of_an_arm_leaves_it_unfinished_not_half_old_and_half_new(
    tmp_path, staged, monkeypatch
):
    """The arm's stage rewrites its selection first and its readings last: a rerun that stops in
    between must not leave the old ``readings.csv`` and ``summary.json`` as the mark of a finished
    arm, or the report would read the old readings beside the new selection."""
    flow, _ = run_arm(tmp_path, "flow", cider={"coco": (0.6, 0.5)})
    old_readings = (flow.output / "readings.csv").read_text()
    # flow is trained again with other windows; its stage 06 stops while scoring
    write_fit(flow, "flow", 1234, cider={"coco": (0.2, 0.9)})
    flow._write_start_receipt({}, {})

    def stops(*arguments, **keywords):
        raise IntegrityError("The stored predictions are corrupt", repair="x")

    with monkeypatch.context() as patch:
        patch.setattr(stage, "score_reading", stops)
        with pytest.raises(IntegrityError, match="corrupt"):
            stage.run(flow)
    assert not any((flow.output / name).exists() for name in stage.FINISHED)
    assert read_json(flow.output / "selection.json")["fits"]["1234"]["coco"]["window"] == 2
    # the rerun that does finish reads the new windows, and the old readings are gone for good
    stage.run(flow)
    assert all((flow.output / name).is_file() for name in stage.FINISHED)
    assert (flow.output / "readings.csv").read_text() != old_readings
    cider = pd.read_csv(flow.output / "readings.csv")
    coco = cider[(cider["metric"] == "CIDEr") & (cider["domain"] == "coco")]
    assert coco[coco["seed"] == "1234"]["value"].tolist() == [0.9]


def test_an_arm_without_its_stage_05_is_not_read(tmp_path, staged):
    ctx = arm_ctx(tmp_path, "sync")
    with pytest.raises(IntegrityError, match="runs after its stage 05"):
        stage.run(ctx)
    assert not ctx.output.exists()


# --------------------------------------------------------------------------------------------------
# The notebook
# --------------------------------------------------------------------------------------------------


def run_notebook(monkeypatch, root: Path, method: str) -> dict:
    """Execute the cells of the stage-06 notebook source as the runner would (the parameters
    cell, then the injected values), with the context's resource checks left out."""
    cells = (
        load_tool("build_notebooks")
        .parse(REPOSITORY / "notebooks" / "src" / "06_evaluation.py")
        .cells
    )
    monkeypatch.setattr(
        context, "open_context", lambda config, stage_name, arm, *, resume: arm_ctx(root, arm)
    )
    monkeypatch.setattr(RunContext, "start", lambda self: self)
    monkeypatch.setattr(RunContext, "finish", lambda self, *args, **kwargs: None)
    injected = {"CONFIG": "configs/coco.toml", "METHOD": method}
    namespace: dict = {}
    for cell in cells:
        if cell.cell_type != "code":
            continue
        exec(compile(cell.source, "06_evaluation", "exec"), namespace)
        if "parameters" in cell.metadata.get("tags", []):
            namespace.update(injected)
    return namespace


def test_the_notebook_shows_the_readings_of_the_arm_only(tmp_path, staged, monkeypatch, capsys):
    write_fit(arm_ctx(tmp_path, "flow"), "flow", 1234)
    write_fit(arm_ctx(tmp_path, "sync"), "sync", 1234)
    run_notebook(monkeypatch, tmp_path, "flow")
    namespace = run_notebook(monkeypatch, tmp_path, "sync")
    assert "Arms" not in capsys.readouterr().out
    assert namespace["summary"]["domains"] == FULL
    assert set(namespace["readings"]["arm"]) == {"sync"}
    assert not np.isnan(namespace["readings"]["value"]).any()
