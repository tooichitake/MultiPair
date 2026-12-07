"""Clean-copy end-to-end test of the per-arm flow on a tiny synthetic project, CPU only.

The project is a fresh copy of src/, configs/, notebooks/, tools/ and sources/ plus synthetic raw
data (``tiny_project.py``): no ``.local``, no runs, no models, no Research Toolkit. The arms run
the way a user runs them, ``runner.main(["--config", C, "--method", ARM])`` without ``--stage``,
with the python engine in this process and the model fakes of ``fakes.pipeline`` (encoders,
judge); the GPU is hidden. The stage notebooks are executed in fresh kernels of
this interpreter on the clone's own ``src`` (``Tiny.notebook``): the first run of stage 01, the
readings of stage 06, and a ``--resume`` pass of every other stage over its finished records,
so that a stale notebook or a failing display cell fails the test.

The steps build on each other in file order (``incremental``): the sync arm alone, the original
arm, the notebooks, then the guards. (The render arms have their own test: test_render_arms.)
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caption_curation import registry
from caption_curation.audit.qjudger import qjudger_answer_schema
from caption_curation.benchmarks import parent_of
from caption_curation.data.pairs import Pairs
from caption_curation.metrics.concepts import mentioned_objects, words
from caption_curation.metrics.word_lists import COCO_CATEGORIES
from caption_curation.selection.priority import long_caption_class
from caption_curation.utils.integrity import IntegrityError, sha256_file
from caption_curation.utils.io import read_json, read_jsonl, read_records, write_jsonl
from fakes import pipeline as fakes
from fakes.dictionaries import ENGINE_FILES, EXTENDED_FILES, check_written_tree
from fakes.paths import commit_all, digests, load_tool
from integration import tiny_project
from integration.tiny_project import CONFIG, FORMAL, FORMAL_PROFILE, SOURCE, Tiny, changes

pytestmark = pytest.mark.slow
SYNC, PCMNET = "sync", "pcmnet"


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_project.build(tmp_path_factory.mktemp("clone"))


@pytest.fixture(scope="module")
def snapshots() -> dict[str, dict[str, dict[str, str]]]:
    """File digests of finished arms, taken when they finished (arm -> stage -> file -> digest)."""
    return {}


def complete(tiny: Tiny, steps: Iterable[tuple[str, str | None]]) -> None:
    for notebook, method in steps:
        assert tiny.receipt(notebook, method)["status"] == "complete", (notebook, method)


@pytest.mark.incremental
class TestTinyProject:
    # ---- stage 01 through its notebook -------------------------------------------------------

    def test_the_notebooks_of_the_clone_are_built_from_their_sources(self, tiny: Tiny) -> None:
        checked = subprocess.run(
            [sys.executable, "tools/build_notebooks.py", "--check"],
            cwd=tiny.root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr

    def test_prepare_runs_through_its_notebook(self, tiny: Tiny) -> None:
        tiny.notebook("--stage", "prepare")
        prepare = tiny.stage("01_prepare")
        assert tiny.receipt("01_prepare")["status"] == "complete"
        assert len(tiny.executed("01_prepare")) == 1
        assert read_json(prepare / "tokens/token_identity.json")["caption_count"] == (
            tiny_project.TRAIN
        )

    def test_stage_01_records_every_benchmark_by_image_and_by_domain(self, tiny: Tiny) -> None:
        prepare = tiny.stage("01_prepare")
        summary = read_json(prepare / "summary.json")["benchmarks"]
        for dataset, split in (
            ("coco", "validation"),
            ("coco", "test"),
            ("flickr30k", "test"),
            ("nocaps", "validation"),
        ):
            directory = prepare / "benchmarks" / dataset / split
            rows = list(read_jsonl(directory / "images.jsonl"))
            references = read_json(directory / "references.json")
            assert summary[dataset][split]["image_count"] == len(rows) == len(references)
            for row in rows:
                reference_words = [len(words(text)) for text in references[row["image_id"]]]
                assert row["reference_mean_words"] == sum(reference_words) / len(reference_words)
        # the images of every NoCaps domain are counted from the data
        subsets = read_json(prepare / "benchmarks/nocaps/validation/subsets.json")
        counts = summary["nocaps"]["validation"]["subset_counts"]
        assert counts == {
            name: list(subsets.values()).count(name) for name in ("in", "near", "out")
        }
        assert sum(counts.values()) == tiny_project.NOCAPS
        # the share of the training captions that mention each COCO object, counted once here
        share = read_json(prepare / "tables/category_share.json")
        texts = [row["text"] for row in read_jsonl(prepare / "tables/captions.jsonl")]
        assert share["captions"] == len(texts) == tiny_project.TRAIN
        assert list(share["categories"]) == list(COCO_CATEGORIES)
        for name, entry in share["categories"].items():
            assert entry["captions"] == sum(name in mentioned_objects(text) for text in texts)
            assert entry["share"] == entry["captions"] / len(texts)
        assert sum(entry["captions"] for entry in share["categories"].values()) > 0
        # every file of the stage is described by its data dictionary (a released pool writes no
        # sample lock)
        check_written_tree(prepare, unverified=("sample-lock.json",))

    # ---- the sync arm alone ------------------------------------------------------------------

    def test_the_sync_arm_runs_its_own_stages_only(self, tiny: Tiny) -> None:
        tiny.run("--method", SYNC)
        complete(
            tiny,
            [
                ("01_prepare", None),
                ("02_features_assignment", None),
                ("05_training", SYNC),
                ("06_evaluation", SYNC),
                ("07_audit", None),  # the audit of the arms of [audit] arms, once, last
            ],
        )
        # a SynC arm needs no renders: stages 03 and 04 never start
        assert not tiny.stage("03_selection").exists()
        assert not tiny.stage("04_pairing").exists()
        # and runs no other arm
        assert not tiny.stage("05_training", PCMNET).exists()
        assert tiny.receipt("06_evaluation", SYNC)["method"] == SYNC

    def test_stage_02_assigns_every_source_arm(self, tiny: Tiny) -> None:
        features = tiny.stage("02_features_assignment")
        selection = read_json(features / "tradeoff/selection.json")
        assert 0.0 <= selection["chosen_weight"] <= 1.0
        for method in ("pcmnet", "sync", "flow"):
            pairs = Pairs.load(features / "methods" / method / "pairs.npz")
            expected = int(np.floor(0.9 * 64)) if method == "sync" else 64
            assert len(pairs) == expected, method
        # the exposure of every method's captions: one picture each for the baselines
        exposure = pd.read_csv(features / "metrics/exposure.csv")
        assert set(exposure.method) == {"pcmnet", "sync", "flow"}
        assert (exposure.pictures_per_caption == 1).all() and exposure.share_of_samples.eq(
            1.0
        ).all()
        assert exposure.set_index("method").captions.to_dict() == {
            "pcmnet": 64,
            "sync": int(np.floor(0.9 * 64)),
            "flow": 64,
        }
        texts = [
            row["text"] for row in read_jsonl(tiny.stage("01_prepare") / "tables/captions.jsonl")
        ]
        k, _ = long_caption_class(texts, registry.main_selection().share)  # the main arm's class
        assert set(exposure.long_caption_min_words) == {k}
        # the flow spreads image use against the first-candidate argmax (the flow at w = 0)
        flow = Pairs.load(features / "methods/flow/pairs.npz")
        argmax = read_json(features / "ties.json")["first_candidate_argmax"]
        assert len(set(flow.image_row.tolist())) >= argmax["unique_images"]

    def test_the_sync_fit_is_trained_and_read_from_its_stored_windows(self, tiny: Tiny) -> None:
        job = read_json(tiny.stage("05_training", SYNC) / "seed_1234/job.json")
        assert job["status"] == "complete" and len(job["windows"]) == 2
        assert job["windows"][-1]["step"] == 2 * (57 // 4)  # the common SynC budget
        # every benchmark of the profile is decoded in every window (Flickr30k, NoCaps and its
        # subsets next to COCO); the weights kept as best are those of the own benchmark
        fit = tiny.stage("05_training", SYNC) / "seed_1234"
        domains = {"coco", "flickr30k", "nocaps", "nocaps-in", "nocaps-near", "nocaps-out"}
        assert job["benchmarks"] == ["coco", "flickr30k", "nocaps"]
        for row in job["windows"]:
            assert set(row["CIDEr"]) == domains
            assert row["CIDEr"]["flickr30k"] >= 0.0
        window = read_json(fit / "windows/window_02/summary.json")
        assert set(window["benchmarks"]) == {"coco", "flickr30k", "nocaps"}
        assert window["benchmarks"]["coco"]["split"] == "test"
        assert window["benchmarks"]["flickr30k"]["images"] == tiny_project.TEST
        assert window["benchmarks"]["nocaps"]["split"] == "validation"
        assert window["benchmarks"]["nocaps"]["images"] == tiny_project.NOCAPS
        assert set(window["benchmarks"]["nocaps"]["subsets"]) == {"in", "near", "out"}
        for name in ("coco", "flickr30k", "nocaps"):
            assert (fit / "windows/window_02" / name / "predictions.jsonl").is_file()
        assert (fit / "window_scores.csv").is_file()
        best = max(job["windows"], key=lambda w: (w["CIDEr"]["coco"], -w["window"]))
        assert job["best"]["window"] == best["window"]
        assert (fit / job["best"]["path"]).is_file() and (fit / job["last"]["path"]).is_file()
        assert not (fit / "latest.json").exists()  # a completed fit has no resume state
        benchmarks = tiny.stage("01_prepare") / "benchmarks"
        # the evaluated split of every benchmark, and the own benchmark's validation split
        for split in ("coco/validation", "coco/test", "flickr30k/test", "nocaps/validation"):
            assert (benchmarks / split / "references.json").is_file(), split
        assert not (benchmarks / "flickr30k/validation").exists()
        assert not (benchmarks / "nocaps/test").exists()  # NoCaps is evaluated on its validation
        # stage 06 read the fit from what it stored: no checkpoint was needed, the windows chose
        evaluation = tiny.stage("06_evaluation", SYNC)
        selection = read_json(evaluation / "selection.json")
        assert selection["metric"] == "CIDEr" and selection["rule"]
        assert selection["windows"] == 2 and selection["protocol_sha256"] is None
        chosen = selection["fits"]["1234"]
        assert set(chosen) == {"coco", "flickr30k", "nocaps"}
        assert chosen["coco"]["window"] == job["best"]["window"]  # the window the fit kept
        for name in ("selection.csv", "windows.csv", "readings.csv", "summary.json"):
            assert (evaluation / name).is_file(), name
        windows = pd.read_csv(evaluation / "windows.csv")
        assert len(windows) == 2 * 6  # two windows, six domains
        readings = pd.read_csv(evaluation / "readings.csv")
        assert set(readings["domain"]) == domains and set(readings["metric"]) == {"Bleu_4", "CIDEr"}
        assert set(readings["seed"].astype(str)) == {"1234", "mean"}
        # the CIDEr of a reading is the one the fit stored for that window
        stored = {row["window"]: row["CIDEr"] for row in job["windows"]}
        for domain in domains:
            parent = parent_of(domain)[0].name  # nocaps-in is read at the window of nocaps
            window = chosen[parent]["window"]
            row = readings[
                (readings["domain"] == domain)
                & (readings["metric"] == "CIDEr")
                & (readings["seed"].astype(str) == "1234")
            ]
            assert row["window"].iloc[0] == window
            assert row["value"].iloc[0] == stored[window][domain], domain
        reading = evaluation / "seed_1234/nocaps-in"
        assert read_json(reading / "window.json")["benchmark"] == "nocaps"
        assert (reading / "scores/corpus.json").is_file()
        for domain in domains:
            assert (evaluation / "review" / f"curves_{domain}.png").is_file(), domain
        assert (evaluation / "review/fits.csv").is_file()
        assert read_json(evaluation / "review/review.json")["fits"][0]["seed"] == 1234
        for gone in ("freeze", "test"):  # no firewall, no freeze, no decode stage
            assert not (evaluation / gone).exists()

    def test_running_a_finished_arm_again_skips_every_step(self, tiny: Tiny) -> None:
        before = tiny.arm_files(SYNC)
        tiny.run("--method", SYNC)
        assert changes(before, tiny.arm_files(SYNC)) == []
        # an explicit stage of a finished arm is refused without --resume (nothing is rerun)
        with pytest.raises(FileExistsError, match="is complete"):
            tiny.run("--stage", "training", "--method", SYNC)
        assert changes(before, tiny.arm_files(SYNC)) == []

    def test_the_sync_panel_is_rated_and_exported_blind(self, tiny: Tiny) -> None:
        audit = tiny.stage("07_audit", SYNC)
        summary = read_json(audit / "summary.json")
        judged = summary["judge"]
        assert judged["panel_captions"] == judged["items"] == judged["distinct_pairs"] == 24
        assert judged["methods"][SYNC]["rated"] == 24 and judged["methods"][SYNC]["invalid"] == 0
        assert set(read_json(audit / "panel.json")) == {"sample"}  # SynC replaces no picture
        records = list(read_records(tiny.stage("07_audit") / "judge/records"))
        assert len(records) == 24 and all(r["key"].startswith("pair:") for r in records)
        assert all(r["parsed"]["status"] == "rated" for r in records)
        # the fake judge answers in the schema the real one is constrained to
        schema = qjudger_answer_schema("Alignment")
        for record in records:
            verdict = json.loads(record["raw"])
            assert set(verdict) == set(schema["required"]), record["key"]
            for group, facets in verdict.items():
                assert set(facets) == set(schema["properties"][group]["required"])
                assert all(facet["score"] in (0, 1, 2, "N/A") for facet in facets.values())
        # the human export is shuffled and blind: images renamed by item number, methods in a key
        assert summary["human"]["exported"] == 8
        panel = (audit / "human/panel.csv").read_text().splitlines()
        assert len(panel) == 1 + 8 and not any(SYNC in line for line in panel)
        key = read_json(audit / "key/key.json")["items"]
        assert len(key) == 8 and all(entry["methods"] == [SYNC] for entry in key)

    # ---- the arms are read one at a time; the report command reads them side by side ----------

    def test_the_finished_sync_arm_is_recorded(self, tiny: Tiny, snapshots: dict) -> None:
        snapshots[SYNC] = tiny.arm_files(SYNC)
        snapshots["judge"] = tiny.judge_records()
        assert snapshots[SYNC]["06_evaluation"] and snapshots[SYNC]["07_audit"]
        assert not snapshots[SYNC]["04_pairing"]  # an arm without renders has no stage 04
        summary = read_json(tiny.stage("06_evaluation", SYNC) / "summary.json")
        assert summary["arm"] == SYNC and summary["windows"] == 2
        assert not tiny.stage("06_evaluation", "all_arms").exists()  # nothing across the arms

    def test_the_original_arm_is_trained_and_read_on_its_own(
        self, tiny: Tiny, snapshots: dict
    ) -> None:
        tiny.run("--method", PCMNET)
        complete(tiny, [("05_training", PCMNET), ("06_evaluation", PCMNET)])
        assert not tiny.stage("07_audit", PCMNET).exists()  # [audit] rates and exports sync only
        job = read_json(tiny.stage("05_training", PCMNET) / "seed_1234/job.json")
        assert job["status"] == "complete" and job["windows"][-1]["step"] == 2 * (57 // 4)
        # every arm is read on every benchmark of the profile, NoCaps and its subsets included
        domains = {"coco", "flickr30k", "nocaps", "nocaps-in", "nocaps-near", "nocaps-out"}
        assert set(read_json(tiny.stage("06_evaluation", PCMNET) / "summary.json")["domains"]) == (
            domains
        )
        for arm in (SYNC, PCMNET):
            fit = tiny.stage("06_evaluation", arm) / "seed_1234"
            assert len(list(read_jsonl(fit / "nocaps/scores/images/part-000000.jsonl"))) == 6
            assert len(read_json(fit / "nocaps-out/scores/corpus.json")["image_ids"]) == 2
        readings = pd.read_csv(tiny.stage("06_evaluation", PCMNET) / "readings.csv")
        assert set(readings["arm"]) == {PCMNET} and set(readings["domain"]) == domains
        assert not tiny.stage("06_evaluation", "all_arms").exists()
        # the arm read earlier is not touched by a later arm
        assert changes(snapshots[SYNC], tiny.arm_files(SYNC)) == []

    def test_stage_06_runs_through_its_notebook(self, tiny: Tiny) -> None:
        before = digests(tiny.stage("06_evaluation", SYNC) / "seed_1234")
        tiny.notebook("--stage", "evaluation", "--method", SYNC, "--resume")
        assert len(tiny.executed("06_evaluation", SYNC)) == 1
        assert tiny.receipt("06_evaluation", SYNC)["status"] == "complete"
        assert digests(tiny.stage("06_evaluation", SYNC) / "seed_1234") == before  # nothing again

    def test_every_stage_describes_its_outputs_in_a_data_dictionary(self, tiny: Tiny) -> None:
        run = tiny.root / SOURCE
        assert (run / "02_features_assignment/metrics/data_dictionary.json").is_file()
        # stages 05 to 07: every listed file pattern is written
        for directory in (
            *(tiny.stage("05_training", arm) for arm in (SYNC, PCMNET)),
            tiny.stage("07_audit", SYNC),
            *(tiny.stage("06_evaluation", name) for name in (SYNC, PCMNET)),
        ):
            dictionary = check_written_tree(directory, unverified=(*ENGINE_FILES, *EXTENDED_FILES))
            assert dictionary["scope"], directory

    # ---- the guards ---------------------------------------------------------------------------

    def test_a_doctored_prediction_file_stops_stage_06_and_a_restored_one_resumes(
        self, tiny: Tiny
    ) -> None:
        evaluation = tiny.stage("06_evaluation", SYNC)
        window = read_json(evaluation / "seed_1234/coco/window.json")
        path = tiny.root / window["predictions"]
        original = path.read_bytes()
        rows = list(read_jsonl(path))
        rows[0]["caption"] = "a green dog on the beach"  # scores differently from the stored CIDEr
        write_jsonl(path, rows)
        try:
            with pytest.raises(IntegrityError, match=r"CIDEr of sync:1234 on coco"):
                tiny.run("--stage", "evaluation", "--method", SYNC, "--resume")
        finally:
            path.write_bytes(original)
        tiny.run("--stage", "evaluation", "--method", SYNC, "--resume")  # read again, in full
        assert read_json(evaluation / "seed_1234/coco/window.json") == window

    # ---- a formal profile trains only under a protocol record --------------------------------

    def test_a_formal_profile_trains_under_a_protocol_record_that_stage_06_reads(
        self, tiny: Tiny
    ) -> None:
        root = tiny.root
        (root / FORMAL).write_text(FORMAL_PROFILE, encoding="utf-8")
        record = root / "protocols/r22-protocol.json"
        # no record: stage 05 refuses before it writes anything
        with pytest.raises(IntegrityError, match="does not exist"):
            tiny.run("--stage", "training", "--method", SYNC, config=FORMAL)
        assert not (root / "runs/tiny-formal").exists()
        # the tool writes the record of the profile, its arms and its benchmarks, from a commit
        with pytest.raises(IntegrityError, match="not a git checkout"):
            load_tool("write_protocol").main(["--profile", FORMAL], root=root)
        commit_all(root, "configs", "src", "notebooks", "tools", "sources", "pyproject.toml")
        assert load_tool("write_protocol").main(["--profile", FORMAL], root=root) == 0
        assert read_json(record)["source_identity"]["git_head"]
        entry = read_json(record)["profiles"][FORMAL]
        assert entry["arms"] == [SYNC] and entry["precision"] == "fp32" and entry["windows"] == 2
        assert [b["name"] for b in entry["benchmarks"]] == ["coco", "flickr30k", "nocaps"]
        assert entry["benchmarks"][2]["subsets"] == {"in": 2, "near": 2, "out": 2}
        # the arm trains without smoke; the record's hash is in the job, the selection, the
        # summaries
        tiny.run("--method", SYNC, config=FORMAL)
        sha = sha256_file(record)
        run = root / "runs/tiny-formal/tiny"
        assert (
            read_json(run / "05_training/pcmnet/sync/seed_1234/job.json")["protocol_sha256"] == sha
        )
        assert read_json(run / "05_training/pcmnet/sync/summary.json")["protocol_sha256"] == sha
        assert read_json(run / "06_evaluation/pcmnet/sync/selection.json")["protocol_sha256"] == sha
        assert read_json(run / "06_evaluation/pcmnet/sync/summary.json")["protocol_sha256"] == sha
        # a profile that drifted from its record is refused, again before anything is written
        drifted = FORMAL_PROFILE.replace(
            'methods = ["sync"]\n', 'methods = ["sync"]\nwindows = 3\n'
        )
        (root / FORMAL).write_text(drifted, encoding="utf-8")
        with pytest.raises(IntegrityError, match=r"differs from the protocol record.*windows"):
            tiny.run("--stage", "training", "--method", SYNC, "--resume", config=FORMAL)

    # ---- every stage notebook, executed in a fresh kernel -------------------------------------

    def test_every_stage_notebook_runs_over_its_finished_records(self, tiny: Tiny) -> None:
        """The notebook of each stage (the display cells included) over the records the fakes
        wrote: a notebook that is stale or whose table cell fails fails here. Stages 01 and 06 ran
        through their notebooks above."""
        runs = [
            ("02_features_assignment", None, ["--stage", "features_assignment"]),
            ("05_training", PCMNET, ["--stage", "training", "--method", PCMNET]),
            ("07_audit", None, ["--stage", "audit"]),
        ]
        failed = {}
        for notebook, method, arguments in runs:
            try:
                tiny.notebook(*arguments, "--resume")
            except AssertionError as error:
                failed[f"{notebook} {method or ''}".strip()] = str(error)
        assert not failed, failed
        for notebook, method, _ in runs:
            code = tiny.executed_code_cells(notebook, method)
            injected = next(c for c in code if "injected-parameters" in c.metadata.get("tags", []))
            assert f"METHOD = {method!r}" in injected.source and CONFIG in injected.source
            assert tiny.receipt(notebook, method)["status"] == "complete"

    # ---- what a changed profile does to a stage that is resumed ------------------------------

    def test_a_changed_identity_only_warns_and_the_stage_continues(self, tiny: Tiny) -> None:
        """Identity differences only warn: a changed setting that leaves the records valid is
        recorded on --resume and the stage continues from its records."""
        before = tiny_project.edit_profile(
            tiny.root, "batch_rows = 16", "batch_rows = 16\nrequest_timeout_seconds = 3600.0"
        )
        try:
            judges = fakes.FakeJudge.loads
            tiny.run("--stage", "audit", "--resume")
            # every pair is rated: resuming the finished stage never builds the engine
            assert fakes.FakeJudge.loads == judges
            warnings = list(read_jsonl(tiny.stage("07_audit") / "warnings.jsonl"))
            assert any(row["kind"] == "configuration" for row in warnings)
        finally:
            (tiny.root / CONFIG).write_text(before, encoding="utf-8")
