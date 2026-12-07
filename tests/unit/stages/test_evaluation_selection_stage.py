"""Stage 06 without models: the fits it reads, the selection of their windows and the review."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from caption_curation.evaluation.selection import RULE
from caption_curation.stages import evaluation as stage
from caption_curation.stages import layout
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import read_json, write_json
from fakes.evaluation import FULL
from fakes.fits import arm_ctx, make_ctx, write_fit

pytestmark = pytest.mark.usefixtures("small_figures")


def test_finished_fits_reads_the_arms_complete_jobs_of_the_configured_seeds(tmp_path):
    ctx = make_ctx(tmp_path, seeds=(1234, 7))
    write_fit(ctx, "sync", 1234)
    write_fit(ctx, "sync", 7)
    write_fit(ctx, "sync", 99)  # a leftover seed that is not part of this study
    write_fit(ctx, "flow", 1234)  # another arm
    fits = stage.finished_fits(ctx)
    assert list(fits) == [1234, 7]
    fit = fits[1234]
    assert (fit.captioner, fit.window_count, fit.pairs) == ("pcmnet", 2, 64)
    assert fit.best["window"] == 2 and fit.best["path"] == "checkpoints/window-02.weights.pt"
    assert fit.directory == layout.fit_dir(ctx, "sync", 1234)
    assert list(stage.finished_fits(make_ctx(tmp_path, "flow"))) == [1234]


def test_stage_06_of_an_arm_runs_after_its_stage_05(tmp_path):
    ctx = make_ctx(tmp_path, seeds=(1234, 7))
    write_fit(ctx, "sync", 1234)
    write_fit(ctx, "sync", 7, status="running")
    with pytest.raises(IntegrityError, match=r"Stage 06 of sync runs after its stage 05.*\[7\]"):
        stage.preflight(ctx)
    with pytest.raises(IntegrityError, match=r"Stage 06 of flow runs after its stage 05"):
        stage.preflight(make_ctx(tmp_path, "flow", seeds=(1234, 7)))


def test_the_fits_of_an_arm_are_those_of_the_protocol_record_in_force(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path, seeds=(1234, 7))
    write_fit(ctx, "sync", 1234)
    write_fit(ctx, "sync", 7)
    assert {fit.protocol_sha256 for fit in stage.finished_fits(ctx).values()} == {None}  # smoke
    monkeypatch.setattr(stage, "require_protocol", lambda ctx: "aa")  # a formal profile
    with pytest.raises(IntegrityError, match=r"trained under the protocol records.*in force"):
        stage.finished_fits(ctx)  # smoke fits are not fits of a formal profile
    write_fit(ctx, "sync", 1234, protocol="aa")
    write_fit(ctx, "sync", 7, protocol="aa")
    assert {fit.protocol_sha256 for fit in stage.finished_fits(ctx).values()} == {"aa"}
    write_fit(ctx, "sync", 7, protocol="bb")  # the record was replaced after this fit
    with pytest.raises(IntegrityError, match=r"7: 'bb'.*in force is 'aa'") as error:
        stage.finished_fits(ctx)
    assert "Train the arm again" in str(error.value.repair)
    monkeypatch.setattr(stage, "require_protocol", lambda ctx: None)  # a smoke profile again
    write_fit(ctx, "sync", 7)
    with pytest.raises(IntegrityError, match="trained under the protocol records"):
        stage.finished_fits(ctx)  # the other fit is a formal one


def test_the_fits_decoded_the_benchmarks_the_profile_lists(tmp_path):
    trained = arm_ctx(tmp_path, "sync")  # coco, flickr30k, nocaps
    write_fit(trained, "sync", 1234)
    write_json(
        trained.stage_directory("training", "sync") / "config.json", {"path": "configs/study.toml"}
    )
    assert [fit.benchmarks for fit in stage.finished_fits(trained).values()] == [
        ["coco", "flickr30k", "nocaps"]
    ]
    # a benchmark dropped after training, or the own benchmark moved: not read around
    for listed in (("coco", "flickr30k"), ("flickr30k", "coco", "nocaps")):
        with pytest.raises(IntegrityError, match=r"sync:1234 decoded \['coco'.*profile lists") as e:
            stage.finished_fits(arm_ctx(tmp_path, "sync", benchmarks=listed))
        assert "configs/study.toml" in str(e.value.repair)  # the profile the fits came from
    # a benchmark added after training: a repair text, not a KeyError at its windows
    short = make_ctx(tmp_path, "flow", benchmarks=("coco", "flickr30k"))
    write_fit(short, "flow", 1234)
    with pytest.raises(IntegrityError, match=r"flow:1234 decoded \['coco', 'flickr30k'\]"):
        stage.finished_fits(arm_ctx(tmp_path, "flow"))


def test_the_own_benchmark_of_a_fit_is_the_first_benchmark_of_the_profile(tmp_path):
    ctx = arm_ctx(tmp_path, "sync")
    directory = write_fit(ctx, "sync", 1234)
    job = read_json(directory / "job.json")
    write_json(directory / "job.json", {**job, "best": {**job["best"], "benchmark": "flickr30k"}})
    with pytest.raises(IntegrityError, match=r"kept its best window on flickr30k"):
        stage.finished_fits(ctx)


def test_the_fits_of_an_arm_have_the_windows_the_profile_trains(tmp_path):
    ctx = make_ctx(tmp_path, seeds=(1234, 7))
    write_fit(ctx, "sync", 1234)
    write_fit(ctx, "sync", 7)
    stage.finished_fits(ctx)
    for seed in (1234, 7):  # one fit short of a window, in turn (the profile trains two)
        path = layout.fit_dir(ctx, "sync", seed) / "job.json"
        job = read_json(path)
        write_json(path, {**job, "windows": job["windows"][:1]})
        with pytest.raises(IntegrityError, match=r"have \{.*\} windows; the profile trains 2"):
            stage.finished_fits(ctx)
        write_json(path, job)
    training = dataclasses.replace(ctx.config.training, windows=3)
    longer = dataclasses.replace(ctx, config=dataclasses.replace(ctx.config, training=training))
    with pytest.raises(IntegrityError, match="the profile trains 3"):
        stage.finished_fits(longer)


def test_the_selection_takes_the_best_window_of_each_benchmark(tmp_path):
    ctx = arm_ctx(tmp_path, "sync")
    cider = {"coco": (0.6, 0.5), "flickr30k": (0.1, 0.3), "nocaps": (0.2, 0.2)}
    write_fit(ctx, "sync", 1234, cider=cider)
    choices = stage.select(ctx, stage.finished_fits(ctx))
    chosen = {name: (c.window, c.step) for name, c in choices[1234].items()}
    # a tie takes the earliest window; each benchmark has its own window
    assert chosen == {"coco": (1, 5), "flickr30k": (2, 10), "nocaps": (1, 5)}
    selection = read_json(ctx.output / "selection.json")
    assert selection["rule"] == RULE and selection["metric"] == "CIDEr"
    assert (selection["arm"], selection["captioner"], selection["windows"]) == ("sync", "pcmnet", 2)
    assert selection["protocol_sha256"] is None
    assert selection["fits"]["1234"]["coco"] == {"window": 1, "step": 5, "CIDEr": 0.6}
    table = pd.read_csv(ctx.output / "selection.csv")
    assert list(table.columns) == [
        "arm",
        "captioner",
        "seed",
        "benchmark",
        "window",
        "step",
        "CIDEr",
    ]
    assert table["benchmark"].tolist() == ["coco", "flickr30k", "nocaps"]
    assert table["window"].tolist() == [1, 2, 1]


def test_windows_csv_has_every_window_of_every_domain(tmp_path):
    ctx = arm_ctx(tmp_path, "sync")
    write_fit(ctx, "sync", 1234, cider={"nocaps": (0.2, 0.3)})
    stage.select(ctx, stage.finished_fits(ctx))
    windows = pd.read_csv(ctx.output / "windows.csv")
    assert list(windows.columns) == [
        "arm",
        "captioner",
        "seed",
        "window",
        "step",
        "domain",
        "CIDEr",
    ]
    assert len(windows) == 2 * len(FULL) and set(windows["domain"]) == set(FULL)
    in_domain = windows[windows["domain"] == "nocaps-in"]
    assert in_domain["window"].tolist() == [1, 2]
    assert in_domain["CIDEr"].tolist() == pytest.approx([0.2, 0.3])  # the subset of the images


def test_the_window_chosen_on_the_own_benchmark_is_the_one_the_fit_kept(tmp_path):
    ctx = arm_ctx(tmp_path, "sync")
    directory = write_fit(ctx, "sync", 1234, cider={"coco": (0.6, 0.5)})
    job = read_json(directory / "job.json")
    assert job["best"]["window"] == 1
    job["best"] = {**job["best"], "window": 2}  # the fit's record disagrees with its windows
    write_json(directory / "job.json", job)
    with pytest.raises(IntegrityError, match=r"window chosen on coco for sync:1234 is 1.*window 2"):
        stage.select(ctx, stage.finished_fits(ctx))


def test_the_review_writes_the_fit_table_the_curves_and_the_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "image_count", lambda ctx, method: 100)
    ctx = arm_ctx(tmp_path, "sync")
    write_fit(ctx, "sync", 1234, cider={"coco": (0.6, 0.5)})
    fits = stage.finished_fits(ctx)
    summary = stage.review(ctx, fits, stage.select(ctx, fits))
    review = ctx.output / "review"
    assert [row["method"] for row in summary["fits"]] == ["sync"]
    assert summary["fits"][0]["chosen"]["coco"]["window"] == 1
    assert {path.name for path in review.glob("curves_*.png")} == {f"curves_{d}.png" for d in FULL}
    table = pd.read_csv(review / "fits.csv")
    assert table.loc[0, "COCO chosen window"] == 1
    assert table.loc[0, "COCO CIDEr (x100)"] == pytest.approx(60.0)
    assert table.loc[0, "Train hours"] == pytest.approx(12.5 / 3600)
    assert read_json(review / "review.json")["reuse"]["sync"]["pool_images"] == 100
    assert (review / "reuse.png").is_file() and (review / "reuse.csv").is_file()


def test_the_image_count_is_the_pool_plus_the_renders_of_a_pairing_arm(tmp_path):
    from caption_curation.data.feature_store import FeatureStore
    from caption_curation.utils.io import write_jsonl

    captions, renders = 6, 2
    ctx = make_ctx(tmp_path, "repair_random")
    prepare = ctx.stage_directory("prepare")
    write_jsonl(
        prepare / layout.TABLES / "images.jsonl",
        [
            {"image_id": f"i{i}", "path": f"pool/{i}.jpg", "sha256": f"s{i}", "caption_row": i}
            for i in range(captions)
        ],
    )
    write_json(prepare / "receipt.json", {"status": "complete"})
    view = ctx.stage_directory("pairing", "repair_random")
    store = FeatureStore(view / layout.FEATURES)
    (view / "values").mkdir(parents=True)
    np.save(view / "values/global.npy", np.zeros((renders, 512), np.float16))
    store.add("clip_global", view / "values/global.npy")
    store.save()
    write_json(view / "receipt.json", {"status": "complete"})
    assert stage.image_count(ctx, "repair_random") == captions + renders
    assert stage.image_count(ctx, "sync") == captions  # a baseline sees the SD pool only
