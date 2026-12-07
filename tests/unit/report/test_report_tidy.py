"""The tidy tables of the report on the synthetic study: their values against the records they
read, and every error path of a builder."""

from __future__ import annotations

import json

import numpy as np
import pytest

from caption_curation.registry import MAIN_METHOD
from caption_curation.report import (
    tidy_audit,
    tidy_config,
    tidy_cost,
    tidy_data,
    tidy_render_use,
    tidy_results,
    tidy_spice,
    tidy_text,
)
from caption_curation.report.errors import (
    BadInputError,
    MissingStratumError,
)
from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records
from fakes.report_tidy import table, where
from fakes.report_tree import CAPTIONS, audit_mean
from fakes.report_tree.audit import PANEL, arm_pair_keys, rating_of

FULL = "repair_all"


# ---- readings, windows and chosen windows ------------------------------------------------------


def test_the_readings_keep_every_seed_and_the_mean_of_them(records: Records) -> None:
    rows = table(tidy_results.results_long, records, "results_long")
    one = {
        "profile": "coco",
        "captioner": "pcmnet",
        "arm": "sync",
        "domain": "coco",
        "metric": "CIDEr",
    }
    seeds = (
        where(rows, **one, seed=1234)
        + where(rows, **one, seed=1235)
        + where(rows, **one, seed=1236)
    )
    (mean,) = where(rows, **one, seed="mean")
    assert len(seeds) == 3 and mean["window"] is None and mean["step"] is None
    assert mean["value"] == pytest.approx(np.mean([row["value"] for row in seeds]))
    assert {row["captioner"] for row in rows} == {"pcmnet", "viecap"}
    assert {row["profile"] for row in rows} == {"coco", "flickr30k", "cc3m", "ss1m"}


def test_a_reading_made_for_other_seeds_than_the_profile_trains_is_refused(fresh) -> None:
    _, study, inputs = fresh()
    profile = study.profile("coco")
    path = profile.directory / "06_evaluation/pcmnet/sync/summary.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"seeds": [1234]}))
    with pytest.raises(BadInputError, match="seeds"):
        table(tidy_results.results_long, Records(study, inputs), "results_long")


def test_the_windows_follow_the_milestones_of_the_budget(records: Records) -> None:
    rows = table(tidy_results.windows_long, records, "windows_long")
    one = where(rows, profile="coco", captioner="pcmnet", arm="sync", seed=1234, domain="coco")
    assert [row["step"] for row in one] == [50, 100, 150]
    assert {row["steps_per_window"] for row in one} == {50} and {row["metric"] for row in one} == {
        "CIDEr"
    }
    assert {row["domain"] for row in where(rows, profile="cc3m")} == {"coco"}


def test_a_window_that_does_not_end_at_its_milestone_is_refused(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / "05_training/pcmnet/sync/summary.json"
    record = json.loads(path.read_text())
    record["budget"]["milestones"][1] = 99
    path.write_text(json.dumps(record))
    with pytest.raises(BadInputError, match="window 2 ends at step 100"):
        table(tidy_results.windows_long, Records(study, inputs), "windows_long")


def test_the_chosen_window_is_the_best_cider_of_the_curve(records: Records) -> None:
    chosen = table(tidy_results.checkpoint_choice, records, "checkpoint_choice")
    curve = table(tidy_results.windows_long, records, "windows_long")
    key = {"profile": "coco", "captioner": "pcmnet", "arm": "sync", "seed": 1235}
    (row,) = where(chosen, **key, benchmark="flickr30k")
    scores = where(curve, **key, domain="flickr30k")
    assert row["CIDEr"] == max(item["value"] for item in scores)
    assert row["window"] == 1 + int(np.argmax([item["value"] for item in scores]))
    assert {item["benchmark"] for item in chosen if item["profile"] == "coco"} == {
        "coco",
        "flickr30k",
        "nocaps",
    }


def test_the_judge_controls_are_the_mean_rating_of_the_sample_captions_under_each_arm(
    records: Records,
) -> None:
    rows = table(tidy_audit.judge_controls, records, "judge_controls")
    directory = records.study.profile("coco").directory
    found = {}
    for arm in (MAIN_METHOD, "repair_one_image"):
        keys = arm_pair_keys(directory, arm)
        ratings = {
            caption: [rating_of(key) for key in listed if rating_of(key) is not None]
            for caption, listed in keys.items()
        }
        rated = {caption: values for caption, values in ratings.items() if values}
        (row,) = where(rows, arm=arm)
        found[arm] = row["mean"]
        assert row["mean"] == pytest.approx(np.mean([np.mean(values) for values in rated.values()]))
        assert row["pairs"] == sum(map(len, keys.values()))
        assert row["rated_pairs"] == sum(map(len, rated.values()))
        assert row["captions"] == len(rated) and row["sample_captions"] == len(PANEL)
        assert row["rated_pairs"] < row["pairs"]  # some pairs were not rated
    assert found[MAIN_METHOD] != pytest.approx(found["repair_one_image"])


# ---- SPICE parts ---------------------------------------------------------------------------------


def test_the_spice_parts_are_the_means_of_the_per_image_tuples_of_each_category(
    records: Records, context
) -> None:
    ctx = BuildContext(records, dict(context.tables))
    rows = tidy_spice.spice_parts(ctx).tables["spice_parts"]
    key = {"profile": "coco", "captioner": "pcmnet", "arm": "sync", "benchmark": "coco"}
    directory = records.study.profile("coco").directory / "06_evaluation/pcmnet/sync"
    for category in tidy_spice.CATEGORIES:
        per_seed = []
        for seed in (1234, 1235, 1236):
            arrays = np.load(directory / f"seed_{seed}/coco/scores/per_image.npz")
            (found,) = where(rows, **key, seed=seed, category=category)
            assert found["recall"] == pytest.approx(
                100 * np.nanmean(arrays[f"spice_{category}_re"])
            )
            assert found["f"] == pytest.approx(100 * np.nanmean(arrays[f"spice_{category}_f"]))
            per_seed.append(found["precision"])
        (mean,) = where(rows, **key, seed="mean", category=category)
        assert mean["precision"] == pytest.approx(np.mean(per_seed))
    assert {row["captioner"] for row in rows} == {"pcmnet", "viecap"}
    assert {row["benchmark"] for row in where(rows, profile="cc3m")} == {"coco"}


def test_spice_parts_whose_all_f_is_not_the_reading_are_refused(fresh) -> None:
    _, study, inputs = fresh()
    directory = study.profile("coco").directory / "06_evaluation/pcmnet/sync/seed_1234/coco/scores"
    arrays = dict(np.load(directory / "per_image.npz"))
    arrays["spice_All_f"] = arrays["spice_All_f"] + 0.01
    np.savez(directory / "per_image.npz", **arrays)
    ctx = BuildContext(Records(study, inputs))
    ctx.tables["results_long"] = table(tidy_results.results_long, ctx.records, "results_long")
    with pytest.raises(BadInputError, match="SPICE"):
        tidy_spice.spice_parts(ctx)


# ---- the use of the re-rendered images -----------------------------------------------------------


def test_the_render_use_counts_the_own_images_the_retention_and_the_words(records: Records) -> None:
    rows = table(tidy_render_use.render_use, records, "render_use")
    profile = records.study.profile("coco")
    arm = profile.directory / "04_pairing" / MAIN_METHOD
    pairs, renders = np.load(arm / "pairs.npz"), np.load(arm / "renders.npz")
    captions = [
        json.loads(line)["text"]
        for line in (profile.directory / "01_prepare/tables/captions.jsonl")
        .read_text()
        .splitlines()
    ]
    count = len(captions)
    source = np.arange(count + len(renders["image_row"]))
    source[renders["image_row"]] = renders["caption_row"]
    own = source[pairs["image_row"]] == pairs["caption_row"]
    kept = np.unique(pairs["caption_row"])
    with_own = np.unique(pairs["caption_row"][own])
    found = {
        (row["measure"], row["group"]): row for row in where(rows, profile="coco", arm=MAIN_METHOD)
    }
    assert found["own_image", "kept"]["value"] == pytest.approx(len(with_own) / len(kept))
    words = np.array([len(text.split()) for text in captions])
    assert found["mean_words", "own_image"]["value"] == pytest.approx(words[with_own].mean())
    without = np.setdiff1d(kept, with_own)
    assert found["mean_words", "no_own_image"]["value"] == pytest.approx(words[without].mean())
    summary = json.loads((arm / "summary.json").read_text())["pool"]["priority"]
    poor = renders["caption_row"][summary["pilot"] : summary["pilot"] + summary["poor_match"]]
    assert found["retained", "poorly_matched"]["value"] == pytest.approx(np.isin(poor, kept).mean())
    assert found["retained", "poorly_matched"]["captions"] == summary["poor_match"]
    on_render = own & (pairs["image_row"] >= count)
    assert found["render_paired_own", "renders"]["value"] == pytest.approx(
        len(np.unique(pairs["image_row"][on_render])) / len(renders["caption_row"])
    )
    base = np.intersect1d(renders["caption_row"], kept)
    with_render = np.unique(pairs["caption_row"][on_render])
    assert found["render_paired_own", "rendered_kept"]["value"] == pytest.approx(
        np.isin(base, with_render).mean()
    )
    assert {row["arm"] for row in where(rows, profile="coco", measure="retained")} >= {
        "pcmnet",
        "sync",
        MAIN_METHOD,
        "repair_no_render",
    }
    sync = where(rows, profile="coco", arm="sync", measure="own_image")
    assert sync[0]["value"] < 1.0  # SynC does not give every kept caption its own picture


def test_a_picture_drawn_from_a_caption_with_the_same_text_is_an_own_picture(fresh) -> None:
    """The method counts a picture drawn from the same text as the caption's own (it matters where
    captions repeat): giving a caption's other-caption picture the text of the caption makes the
    caption have an own image."""
    _, study, inputs = fresh()
    profile = study.profile("coco")
    ctx = BuildContext(Records(study, inputs))
    before = {
        (row["arm"], row["measure"], row["group"]): row
        for row in tidy_render_use.render_use(ctx).tables["render_use"]
        if row["profile"] == "coco"
    }
    pairs = np.load(profile.directory / "04_pairing" / MAIN_METHOD / "pairs.npz")
    without = np.setdiff1d(
        pairs["caption_row"], pairs["caption_row"][pairs["role"] == 1]
    )  # kept captions with no own picture
    caption = int(without[0])
    other = int(
        pairs["image_row"][(pairs["caption_row"] == caption) & (pairs["image_row"] < CAPTIONS)][0]
    )
    path = profile.directory / "01_prepare/tables/captions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[other]["text"] = rows[caption]["text"]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    after = {
        (row["arm"], row["measure"], row["group"]): row
        for row in tidy_render_use.render_use(BuildContext(Records(study, inputs))).tables[
            "render_use"
        ]
        if row["profile"] == "coco"
    }
    key = (MAIN_METHOD, "own_image", "kept")
    assert after[key]["captions"] == before[key]["captions"]
    gained = (after[key]["value"] - before[key]["value"]) * after[key]["captions"]
    assert gained >= 1 - 1e-9


# ---- generated captions -------------------------------------------------------------------------


def test_diversity_and_objects_have_a_mean_over_the_seeds(records: Records) -> None:
    diversity = table(tidy_text.diversity, records, "diversity")
    key = {"profile": "coco", "captioner": "pcmnet", "arm": "sync", "benchmark": "flickr30k"}
    seeds = [
        where(diversity, **key, seed=seed)[0]["vocabulary_used"] for seed in (1234, 1235, 1236)
    ]
    assert where(diversity, **key, seed="mean")[0]["vocabulary_used"] == pytest.approx(
        np.mean(seeds)
    )
    objects = table(tidy_text.objects, records, "objects")
    bands = where(objects, **key, seed="mean")
    assert [row["band"] for row in bands] == ["all", 0, 1, 2, 3]
    band = bands[2]
    assert band["instances"] == 200 and band["categories"] == 2 and band["upper"] == 0.03
    assert band["recall"] == pytest.approx(band["hits"] / band["instances"])


def test_the_annotated_objects_of_a_band_are_the_same_in_every_seed(fresh) -> None:
    _, study, inputs = fresh()
    path = (
        study.profile("coco").directory / "06_evaluation/pcmnet/sync/seed_1235/coco/extended.json"
    )
    record = json.loads(path.read_text())
    record["chair"]["recall_by_band"][0]["instances"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(BadInputError, match="different numbers of annotated objects"):
        table(tidy_text.objects, Records(study, inputs), "objects")


def test_the_terciles_are_a_stable_rank_over_the_order_of_the_table() -> None:
    lengths = np.array([5.0, 5.0, 3.0, 9.0, 5.0, 7.0, 1.0, 9.0, 2.0])
    groups = tidy_text.length_groups(lengths)
    assert groups.tolist() == [1, 1, 0, 2, 1, 2, 0, 2, 0]  # ranks: ties keep the table order
    assert np.bincount(groups).tolist() == [3, 3, 3]
    assert tidy_text.length_groups(np.array([1.0, 2.0, 3.0, 4.0])).tolist() == [0, 0, 1, 2]
    straddling = tidy_text.length_groups(np.array([1.0, 5.0, 5.0, 5.0, 5.0, 9.0]))
    assert straddling.tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
    ]  # a tie across a boundary splits in table order


def test_the_groups_split_the_difference_of_the_main_arm_and_the_control(records: Records) -> None:
    rows = table(tidy_text.image_groups, records, "image_groups")
    key = {"profile": "coco", "captioner": "pcmnet", "benchmark": "coco"}
    (everything,) = where(rows, **key, grouping="all")
    parts = where(rows, **key, grouping="length")
    assert everything["images"] == 12 and [row["images"] for row in parts] == [4, 4, 4]
    for row in rows:
        assert row["share_higher"] + row["share_equal"] + row["share_lower"] == pytest.approx(1.0)
    average = sum(row["mean_difference"] * row["images"] for row in parts) / 12
    assert average == pytest.approx(everything["mean_difference"])
    assert everything["share_equal"] == pytest.approx(1 / 12)  # the image every arm scores alike
    assert {row["group"]: row["share_equal"] for row in parts}[1] == pytest.approx(1 / 4)
    assert {row["group"] for row in where(rows, **key, grouping="rarity")} == {1, 2, 3, 4}
    assert {row["control"] for row in rows} == {"sync"} and {row["arm"] for row in rows} == {
        MAIN_METHOD
    }


# ---- audit --------------------------------------------------------------------------------------


def test_the_audit_lists_each_audited_arm_by_stratum(records: Records) -> None:
    rows = table(tidy_audit.audit, records, "audit")
    ours = where(rows, profile="coco", arm=MAIN_METHOD)
    assert [row["stratum"] for row in ours] == [
        "sample",
        "own",
        "other",
        "render",
        "render_own",
        "render_other",
    ]
    assert [row["stratum"] for row in where(rows, profile="coco", arm="sync")] == ["sample"]
    assert {row["arm"] for row in where(rows, profile="ss1m")} == {"sync", "pcmnet", MAIN_METHOD}
    for row in rows:  # the arm's own pairs, not the control's of the same captions
        assert row["mean"] == audit_mean(row["arm"], row["stratum"], row["profile"])


def test_the_paired_differences_include_the_comparison_with_the_pcmnet_data(
    records: Records,
) -> None:
    rows = table(tidy_audit.audit_paired, records, "audit_paired")
    keys = [row["key"] for row in where(rows, profile="coco", arm=MAIN_METHOD)]
    assert "sample" in keys and "sample:pcmnet" in keys and "other_vs_own" in keys
    (row,) = where(rows, profile="coco", arm=MAIN_METHOD, key="sample:pcmnet")
    assert row["before"] == "pcmnet" and row["after"] == MAIN_METHOD and row["stratum"] == "sample"
    assert row["difference"] == round(row["after_mean"] - row["before_mean"], 1)
    assert row["captions"] == 800


def test_a_main_audit_without_the_comparison_with_original_names_the_order_rule(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"07_audit/{MAIN_METHOD}/judge.json"
    record = json.loads(path.read_text())
    del record["paired"]["sample:pcmnet"]
    path.write_text(json.dumps(record))
    with pytest.raises(MissingStratumError) as caught:
        table(tidy_audit.audit, Records(study, inputs), "audit")
    assert "pcmnet before the main arm in [audit] arms" in str(caught.value)


def test_an_audited_arm_without_the_comparison_with_its_control_is_refused(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"07_audit/{MAIN_METHOD}/judge.json"
    record = json.loads(path.read_text())
    del record["paired"]["sample"]
    path.write_text(json.dumps(record))
    with pytest.raises(MissingStratumError, match=r"paired\['sample'\]"):
        table(tidy_audit.audit, Records(study, inputs), "audit")


def test_a_study_that_audits_no_arm_cannot_build_the_audit_tables(fresh) -> None:
    from caption_curation.report.manifest import OUTPUTS
    from fakes.report_tree import SourceSpec

    spec = {"coco": SourceSpec("coco", {"pcmnet": ("sync", MAIN_METHOD)})}
    _, study, _ = fresh(spec)
    needs = {output.name: study.unmet(output.needs) for output in OUTPUTS}
    assert needs["audit"] == [f"the audit of the arm {MAIN_METHOD} of coco"]
    assert needs["audit_paired"] == needs["audit"]


# ---- cost ---------------------------------------------------------------------------------------


def test_the_wall_seconds_are_summed_over_the_invocations() -> None:
    events = [
        {"event": "start", "started_unix": 100.0},
        {"event": "failed", "finished_unix": 130.0},
        {"event": "start", "started_unix": 200.0},
        {"event": "complete", "finished_unix": 207.0},
    ]
    assert tidy_cost.seconds_of(events) == (37.0, 2, 0)
    assert tidy_cost.seconds_of(events[:1] + events[2:]) == (7.0, 2, 1)  # the first never ended
    assert tidy_cost.seconds_of(events[:3]) == (30.0, 2, 1)  # the last never ended
    assert tidy_cost.seconds_of([]) == (0.0, 0, 0)


def test_the_cost_has_a_row_per_stage_and_counts_a_shared_retrieval_once(records: Records) -> None:
    rows = table(tidy_cost.cost, records, "cost")
    (prepare,) = where(rows, profile="coco", stage="prepare")
    assert prepare["wall_seconds"] == 37.0 and prepare["invocations"] == 2
    assert prepare["bytes_written"] == 4096 and prepare["io_scope"] == "process"
    pairing = {row["arm"]: row for row in where(rows, profile="coco", stage="pairing")}
    carriers = [arm for arm, row in pairing.items() if row["retrieval_seconds"] is not None]
    assert carriers == ["repair"]  # the first arm of the key, in registry order
    assert set(pairing[carriers[0]]["shared_with"].split(";")) == {
        "repair_argmax",
        "repair_no_reuse",
        "repair_all",
        "repair_sd14",
        "repair_random",
        "repair_related1",
        "repair_related2",
        "repair_one_image",
    }
    assert pairing["repair_no_render"]["front_end_key"] is None
    assert (
        pairing[MAIN_METHOD]["renders"] == "bank reused"
        and pairing[MAIN_METHOD]["pictures_drawn"] == 0
    )
    (training,) = where(rows, profile="coco", captioner="pcmnet", arm="sync", stage="training")
    assert training["train_seconds"] == pytest.approx(
        np.mean([100.0 + seed % 7 for seed in (1234, 1235, 1236)])
    )
    (audit,) = where(rows, profile="coco", stage="audit")  # one stage of the source
    assert audit["arm"] is None


# ---- hyperparameters ----------------------------------------------------------------------------


def test_every_setting_has_its_source_and_the_derived_values_name_their_record(
    records: Records,
) -> None:
    rows = table(tidy_config.hyperparameters, records, "hyperparameters")
    key = {"profile": "coco", "captioner": "pcmnet"}

    def value(section: str, name: str) -> dict:
        return where(rows, **key, section=section, key=name)[0]

    assert value("pcmnet", "batch_size")["value"] == 128
    assert value("pcmnet", "batch_size")["source"] == "config default"
    assert (
        value("training", "windows")["source"] == "profile"
        and value("training", "windows")["value"] == 3
    )
    assert (
        value("derived", "total_steps")["value"] == 150
        and value("derived", "total_steps")["source"] == "derived"
    )
    assert (
        value("derived", "reuse_weight")["value"] == 0.036
        and value("derived", "seed_count")["value"] == 3
    )
    assert json.loads(value("training", "seeds")["value"]) == [1234, 1235, 1236]
    assert not where(rows, **key, section="viecap") and not where(rows, **key, key="memory_cgroup")
    assert where(rows, profile="coco", captioner="viecap", section="viecap")
    assert value("audit", "engine.max_num_seqs")["value"] == 128


# ---- the fits behind the records, receipts and the judge file ----------------------------------


def test_a_pair_record_written_after_the_fits_names_the_stage_and_the_command(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"04_pairing/{MAIN_METHOD}/summary.json"
    record = json.loads(path.read_text())
    record["data_metrics"]["all"]["pairs"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(BadInputError) as caught:
        table(tidy_data.pairs, Records(study, inputs), "pairs")
    assert "stage pairing" in str(caught.value)
    assert f"--method {MAIN_METHOD} --stage pairing --resume" in str(caught.value)


def test_seeds_trained_on_different_pairs_are_refused(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / "05_training/pcmnet/sync/seed_1235/job.json"
    record = json.loads(path.read_text())
    record["identity"]["pairs"] = "e" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(BadInputError, match="different sets of pairs"):
        table(tidy_data.pairs, Records(study, inputs), "pairs")


@pytest.mark.parametrize("status", ["failed", "running"])
def test_a_record_of_a_stage_that_did_not_end_complete_is_refused(fresh, status: str) -> None:
    from caption_curation.report.errors import StageNotCompleteError

    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"04_pairing/{MAIN_METHOD}/receipt.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"status": status}))
    records = Records(study, inputs)
    with pytest.raises(StageNotCompleteError) as caught:
        records.get(study.profile("coco"), "pairing_summary", arm=MAIN_METHOD)
    assert status in str(caught.value) and "--stage pairing" in str(caught.value)
    with pytest.raises(StageNotCompleteError):
        records.get(study.profile("coco"), "receipt:pairing", arm=MAIN_METHOD)


@pytest.mark.parametrize(
    ("change", "message"),
    [({"arm": "sync"}, "not of"), ({"control": "pcmnet"}, "against the control")],
)
def test_a_judge_file_of_another_arm_or_with_another_control_is_refused(
    fresh, change: dict, message: str
) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"07_audit/{MAIN_METHOD}/judge.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(BadInputError, match=message):
        table(tidy_audit.audit, Records(study, inputs), "audit")
