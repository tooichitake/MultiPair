"""The render arms on the tiny synthetic project: stage 03 (selection) and stage 04 (pairing) end to
end, CPU only, with the fakes of the pinned models and of the render generator.

The project is the clean copy of ``tiny_project`` with a profile that selects 8 pilot captions and
renders 16 of its 64 captions. A render is a small JPEG named after its caption, so that the fake
encoders put it near the caption's text; nothing here drawn or encoded by a real model. The steps
build on each other in file order (``incremental``): the main arm runs its whole chain, the arm
without renders and the random arm follow, then the arms that change one component, then the
guards.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caption_curation.config import load_config
from caption_curation.context import open_context
from caption_curation.data.feature_store import FeatureStore
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.data.tables import CaptionTable
from caption_curation.retrieval import frontend
from caption_curation.selection.priority import long_caption_class
from caption_curation.stages import layout
from caption_curation.stages import pairing as pairing_stage
from caption_curation.utils import env
from caption_curation.utils.integrity import IntegrityError, sha256_file
from caption_curation.utils.io import read_json
from fakes.dictionaries import check_written_tree
from fakes.paths import digests
from integration import tiny_project
from integration.render_project import (
    ARGMAX,
    FULL,
    MAIN,
    NO_PRICE,
    NO_RENDERS,
    ONE_IMAGE,
    PILOT,
    PROFILE,
    RANDOM,
    REDRAW,
    RELATED1,
    RELATED2,
    RENDERS,
    TINY_SHARE,
    TINY_SHARES,
    arms_that_fit,
    bank_of,
    main_pilot_rows,
    pairs_of,
    steps_of,
    use_arms,
)
from integration.tiny_project import CONFIG, Tiny

pytestmark = [
    pytest.mark.slow,
    pytest.mark.usefixtures("arms_fit_the_tiny_project", "render_fakes"),
]


# What only the arm that renders every caption writes (the other arms' dictionaries list it too)
FULL_ARM_FILES = (
    "metrics/selection_analysis.json",
    "metrics/captured_curve.csv",
    "metrics/gain_hist.csv",
)


def check_dictionary(directory: Path, *, absent_ok: tuple[str, ...] = ()) -> None:
    check_written_tree(directory, unverified=absent_ok)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tiny_project.build(tmp_path_factory.mktemp("clone"))
    with (root / CONFIG).open("a", encoding="utf-8") as stream:
        stream.write("\n[sync]\nkeep_ratio = 0.5\n" + PROFILE)
    return root


@pytest.mark.incremental
class TestRenderArms:
    # ---- the main arm runs its own chain -------------------------------------------------------

    def test_the_plan_of_an_arm_lists_its_own_chain_only(self, tiny: Tiny) -> None:
        assert steps_of(MAIN) == [
            ("prepare", None),
            ("features_assignment", None),
            ("selection", None),
            ("pairing", MAIN),
            ("training", MAIN),
            ("evaluation", MAIN),
        ]
        # the arm without renders reads no ranking and runs no other arm's stage
        assert steps_of(NO_RENDERS) == [
            ("prepare", None),
            ("features_assignment", None),
            ("pairing", NO_RENDERS),
            ("training", NO_RENDERS),
            ("evaluation", NO_RENDERS),
        ]

    def test_the_main_arm_runs_selection_pairing_training_and_its_readings(
        self, tiny: Tiny, drawn: list
    ) -> None:
        tiny.run("--method", MAIN)
        for notebook, method in (
            ("01_prepare", None),
            ("02_features_assignment", None),
            ("03_selection", None),
            ("04_pairing", MAIN),
            ("05_training", MAIN),
            ("06_evaluation", MAIN),
        ):
            assert tiny.receipt(notebook, method)["status"] == "complete", (notebook, method)
        assert not tiny.stage("05_training", "sync").exists()  # no other arm runs
        assert not tiny.stage("04_pairing", NO_RENDERS).exists()
        summary = read_json(tiny.stage("06_evaluation", MAIN) / "summary.json")
        assert summary["arm"] == MAIN and summary["windows"] == 2  # read from the stored windows

    def test_the_pilot_is_rendered_by_stage_03_and_the_rest_of_the_set_by_stage_04(
        self, tiny: Tiny, drawn: list
    ) -> None:
        pilot = np.load(tiny.stage("03_selection") / "pilot/rows.npy")
        assert len(pilot) == PILOT and (np.diff(pilot) > 0).all()
        bank = bank_of(tiny)
        columns = np.load(tiny.stage("04_pairing", MAIN) / "renders.npz")
        rows = columns["caption_row"]
        assert len(rows) == len(set(rows.tolist())) == RENDERS and set(pilot) <= set(rows)
        assert bank.covered(rows).all() and len(bank) == RENDERS
        # nothing is drawn twice: the pilot first (chunks of 6), then only the missing 8
        flat = [row for call in drawn for row in call]
        assert sorted(flat) == sorted(rows.tolist()) and len(flat) == RENDERS
        assert drawn[0] == pilot[:6].tolist()

    def test_stage_03_writes_the_ranking_the_gates_and_its_data_dictionary(
        self, tiny: Tiny
    ) -> None:
        selection = tiny.stage("03_selection")
        summary = read_json(selection / "summary.json")
        order = np.load(selection / "ranking/order.npy")
        assert sorted(order.tolist()) == list(range(tiny_project.TRAIN))
        assert summary["gates"]["ranking_is_a_permutation"] and summary["gates"]["labels_finite"]
        assert summary["features"]["columns"] == 44 + 3 * (3 + 3)  # 101 with 16 components
        assert summary["pilot"]["size"] == PILOT
        labels = np.load(selection / "pilot/labels.npz")
        assert np.allclose(labels["gain"], labels["fit_render"] - labels["fit_sd"])
        check_dictionary(selection)
        assert (selection / "figures/selection.png").is_file()

    def test_stage_03_records_the_gates_sel_and_r_and_the_sources_retention_bar(
        self, tiny: Tiny
    ) -> None:
        selection = tiny.stage("03_selection")
        gates = read_json(selection / "summary.json")["gates"]
        assert gates["sel_passes"] is True and gates["loo_r2_reaches_min_r2"] is True
        assert gates["pilot_inside_the_render_count_of_every_trained_arm"] is True
        # R: the pilot's renders are in the bank, all hashed again (fewer than 100), none failed
        assert gates["pilot_renders"] == {
            "computed": True,
            "pilot_renders": PILOT,
            "covered_before": 0,
            "drawn": PILOT,
            "failed_slots": 0,
            "verified_pictures": PILOT,
        }
        # the bar of the feature columns is this source's min_score, not the COCO literal
        sync = Pairs.load(tiny.stage("02_features_assignment") / "methods/sync/pairs.npz")
        identity = read_json(selection / "identity.json")
        assert identity["stage_02"]["min_score"] == float(sync.score.min()) != 0.7539

    def test_the_pairs_of_the_main_arm_have_their_roles_and_come_from_the_union_pool(
        self, tiny: Tiny
    ) -> None:
        arm = tiny.stage("04_pairing", MAIN)
        pairs = pairs_of(tiny, MAIN)
        pool = tiny_project.TRAIN
        pairs.validate(pool, pool + RENDERS)
        assert set(np.unique(pairs.role)) == {ROLE_OWN, ROLE_OTHER}
        assert ((pairs.image_row >= pool) == (pairs.origin == 1)).all()
        assert pairs.origin.any()  # the renders reach the pairs
        summary = read_json(arm / "summary.json")
        groups = summary["pool"].pop("priority")  # what the groups are made of: tested below
        assert sum(groups[name] for name in ("pilot", "poor_match", "long_captions")) == (RENDERS)
        assert summary["pool"] == {
            "sd_pictures": pool,
            "renders": RENDERS,
            "union": pool + RENDERS,
            "render_share_of_captions": RENDERS / pool,
            "renders_in_pairs": len(np.unique(pairs.image_row[pairs.origin == 1])),
        }
        assert all(summary["invariants"].values()) and len(summary["invariants"]) >= 9
        record = summary["pairing"]
        assert record["pairs"] == len(pairs) and record["reuse_weight_searched"] is True
        assert record["keep_count"] == 32 and record["kept_pairs"] == 32  # [sync] keep_ratio
        assert (arm / "tradeoff/selection.json").is_file()
        # gate P of the plan: the numbers it asks for, recorded
        gates = summary["gates"]
        assert gates["passes"] is True and gates["invariants_failed"] == 0
        assert gates["kept_captions"] == gates["captions_with_pairs"] == 32
        assert gates["pairs_as_constructed"] == gates["pairs"] == len(pairs)
        assert gates["bank_missing"] == 0 and gates["reuse_weight_searched"] is True
        assert gates["exit_share"] == record["first_flow_left"] / pool
        assert gates["reuse_weight"] == record["reuse_weight"] and gates["max_reuse"] >= 1
        assert 0 < gates["own_pair_share"] < 1 and 0 < gates["render_pair_share"] < 1
        # gate R: the arm's own renders, all of them (fewer than 100), were hashed again
        assert summary["renders"]["ensure"]["verified_pictures"] == RENDERS
        ensure = summary["renders"]["ensure"]  # the pilot came from stage 03: only the rest drawn
        device = env.device_name(load_config(tiny.root / CONFIG).render.device)
        assert ensure["drawn"] == RENDERS - PILOT and ensure["device"] == device
        assert ensure["images_per_second"] == pytest.approx(ensure["drawn"] / ensure["seconds"])
        assert summary["recipe"]["renderer"] == "flux4b"
        assert summary["render_gain"]["captions"] == RENDERS
        assert summary["recipe"]["bank_directory"] == "data/raw/synthimgcap_coco_flux4b"
        # the arm's feature view holds the renders, image row = pool size + position
        view = FeatureStore.open(arm / layout.FEATURES)
        assert len(view["siglip_image"]) == len(view["clip_global"]) == RENDERS
        check_dictionary(arm, absent_ok=FULL_ARM_FILES)

    def test_the_exposure_of_the_main_arm_counts_the_pictures_of_its_kept_captions(
        self, tiny: Tiny
    ) -> None:
        arm = tiny.stage("04_pairing", MAIN)
        pairs = pairs_of(tiny, MAIN)
        texts = CaptionTable.load(tiny.stage("01_prepare") / layout.TABLES).texts
        k, long_caption = long_caption_class(texts, TINY_SHARE)  # the main arm's class
        pictures = np.bincount(pairs.caption_row, minlength=tiny_project.TRAIN)
        exposure = read_json(arm / "summary.json")["exposure"]
        assert exposure["kept_captions"] == 32 and exposure["samples"] == len(pairs)
        assert exposure["long_caption_min_words"] == k
        rows = exposure["by_pictures_per_caption"]
        assert [row["pictures_per_caption"] for row in rows] == sorted(set(pictures[pictures > 0]))
        for row in rows:
            group = pictures == row["pictures_per_caption"]
            assert row["captions"] == group.sum() and row["samples"] == pictures[group].sum()
            assert row["long_captions"] == (group & long_caption).sum()
        assert sum(row["share_of_samples"] for row in rows) == pytest.approx(1.0)
        table = pd.read_csv(arm / "metrics/exposure.csv")
        assert table.to_dict("records") == rows  # the CSV holds the summary's rows
        assert len(rows) > 1  # the construction gives a caption an own picture and others

    def test_renders_npz_is_the_file_the_audit_reads_with_the_banks_identity_of_each_render(
        self, tiny: Tiny
    ) -> None:
        """The handoff to stage 07: the render set in image order, each render named by the id and
        the SHA-256 of its bank entry (one set of columns, written for every arm)."""
        columns = np.load(tiny.stage("04_pairing", MAIN) / "renders.npz")
        assert set(columns.files) == {"caption_row", "image_row", "image_id", "sha256"}
        rows = columns["caption_row"]
        assert columns["image_row"].tolist() == (tiny_project.TRAIN + np.arange(RENDERS)).tolist()
        bank = bank_of(tiny)
        bank_rows = bank.rows_of(rows)
        assert (bank_rows >= 0).all()
        assert columns["sha256"].tolist() == bank.column("sha256")[bank_rows].tolist()
        assert columns["image_id"].tolist() == bank.column("image_id")[bank_rows].tolist()
        for row, digest in zip(rows[:3], columns["sha256"][:3], strict=True):
            assert sha256_file(bank.image_path(int(row))) == digest  # the picture is the file

    def test_training_reads_the_pairs_and_the_renders_of_the_arm(self, tiny: Tiny) -> None:
        job = read_json(tiny.stage("05_training", MAIN) / "seed_1234/job.json")
        assert job["status"] == "complete" and job["pairs"] == len(pairs_of(tiny, MAIN))
        assert job["windows"][-1]["step"] == 2 * (32 // 4)  # the SynC budget, not this arm's pairs

    def test_a_finished_arm_run_again_skips_every_step(self, tiny: Tiny, drawn: list) -> None:
        before = {
            notebook: digests(tiny.stage(notebook, MAIN if notebook != "03_selection" else None))
            for notebook in ("03_selection", "04_pairing", "05_training")
        }
        calls = len(drawn)
        tiny.run("--method", MAIN)
        after = {
            notebook: digests(tiny.stage(notebook, MAIN if notebook != "03_selection" else None))
            for notebook in before
        }
        assert before == after and len(drawn) == calls

    def test_resuming_the_pairing_stage_redoes_no_section(
        self, tiny: Tiny, drawn: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = digests(tiny.stage("04_pairing", MAIN))
        drawn_before = len(drawn)
        calls = []
        monkeypatch.setattr(frontend, "retrieval_prefix", lambda *a, **k: calls.append(a))
        tiny.run("--stage", "pairing", "--method", MAIN, "--resume")
        after = digests(tiny.stage("04_pairing", MAIN))
        changed = sorted(
            name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
        )
        # only the stage's own bookkeeping changes (receipt, invocations, logs, notebooks)
        assert all(
            name.split("/")[0]
            in {
                "receipt.json",
                "invocations.jsonl",
                "events.jsonl",
                "logs",
                "config.json",
                "warnings.jsonl",
                "summary.json",
                "metrics",
            }
            or name.endswith(".png")
            for name in changed
        ), changed
        assert pairs_of(tiny, MAIN).role is not None and not calls and len(drawn) == drawn_before

    def test_the_main_arm_serves_the_ranking_in_groups_and_gives_three_other_pictures(
        self, tiny: Tiny
    ) -> None:
        arm = tiny.stage("04_pairing", MAIN)
        rows = np.load(arm / "renders.npz")["caption_row"].tolist()
        summary = read_json(arm / "summary.json")
        groups = summary["pool"]["priority"]
        # a quarter of the 64 captions: the pilot, ascending, then the poorly matched group
        # (round(0.0737 x 64)), then the long captions; the class holds at least a quarter of the
        # captions, so the long captions fill the count
        assert len(rows) == summary["pool"]["renders"] == RENDERS
        assert rows[:PILOT] == sorted(main_pilot_rows(tiny))
        assert (groups["pilot"], groups["poor_match"]) == (PILOT, 5)
        assert sum(groups[name] for name in ("pilot", "poor_match", "long_captions")) == (RENDERS)
        assert groups["poor_match_count"] == 5 and groups["poor_match_pool_captions"] == 9
        assert groups["long_class_captions"] >= TINY_SHARE * tiny_project.TRAIN
        # the method's other pictures: three passes, the later two for captions with an own pair
        assert summary["recipe"]["selector"] == "priority" and summary["recipe"]["share"] == (
            TINY_SHARE
        )
        assert summary["recipe"]["construction"] == "multi_image"
        identity = read_json(arm / "identity.json")
        assert (
            identity["selector"] == "priority"
            and identity["other_pictures_per_caption"] == 3
            and identity["passes_without_an_own_pair"] == 1
        )
        rule = read_json(arm / "pairing.json")["other_pictures_rule"]
        assert rule["kept_captions"] == 32 and summary["other_pictures_rule"] == rule
        assert {"poor_match_share", "poor_match_pool_share", "stage_03"} <= set(
            identity["selection"]
        )
        assert summary["gates"]["passes"] and all(summary["invariants"].values())
        pairs = pairs_of(tiny, MAIN)
        owned = np.bincount(pairs.caption_row[pairs.role == ROLE_OWN], minlength=64) > 0
        others = np.bincount(pairs.caption_row[pairs.role == ROLE_OTHER], minlength=64)
        assert 2 <= others.max() <= 3 and (others[~owned] <= 1).all()
        check_dictionary(arm, absent_ok=FULL_ARM_FILES)

    # ---- the arm without renders, and the random arm ------------------------------------------

    def test_the_arm_without_renders_searches_its_own_weight_and_pools_no_render(
        self, tiny: Tiny, drawn: list
    ) -> None:
        drawn_before = len(drawn)
        tiny.run("--method", NO_RENDERS)
        for notebook in ("04_pairing", "05_training", "06_evaluation"):
            assert tiny.receipt(notebook, NO_RENDERS)["status"] == "complete", notebook
        arm = tiny.stage("04_pairing", NO_RENDERS)
        summary = read_json(arm / "summary.json")
        assert summary["pairing"]["reuse_weight_searched"] is True  # w belongs to its own pool
        assert (arm / "tradeoff/selection.json").is_file() and summary["pool"]["renders"] == 0
        # an arm without renders has the audit's four columns, with no row
        empty = np.load(arm / "renders.npz")
        assert set(empty.files) == {"caption_row", "image_row", "image_id", "sha256"}
        assert all(len(empty[name]) == 0 for name in empty.files)
        assert summary["gates"]["passes"] and summary["gates"]["render_pair_share"] == 0.0
        assert summary["recipe"]["bank_directory"] is None
        pairs = pairs_of(tiny, NO_RENDERS)
        assert not pairs.origin.any() and (pairs.image_row < tiny_project.TRAIN).all()
        assert summary["front_end"] == {"source": "stage 02 prefix"}
        # no priority set: the long class is still the main arm's, so the arms compare
        assert summary["exposure"]["samples"] == len(pairs)
        assert (
            summary["exposure"]["long_caption_min_words"]
            == (
                read_json(tiny.stage("04_pairing", MAIN) / "summary.json")["exposure"][
                    "long_caption_min_words"
                ]
            )
        )
        assert len(drawn) == drawn_before
        assert len(FeatureStore.open(arm / layout.FEATURES).index["arrays"]) == 0
        check_dictionary(arm, absent_ok=("../front_ends/", *FULL_ARM_FILES))

    def test_the_random_arm_needs_no_selection_and_draws_only_what_the_bank_lacks(
        self, tiny: Tiny, drawn: list
    ) -> None:
        drawn_before = len(drawn)
        tiny.run("--method", RANDOM)
        rows = np.load(tiny.stage("04_pairing", RANDOM) / "renders.npz")["caption_row"]
        main_rows = np.load(tiny.stage("04_pairing", MAIN) / "renders.npz")["caption_row"]
        assert len(rows) == RENDERS and set(rows) != set(main_rows)
        flat = [row for call in drawn[drawn_before:] for row in call]
        assert sorted(flat) == sorted(set(rows.tolist()) - set(main_rows.tolist()))
        bank = bank_of(tiny)
        assert bank.covered(np.union1d(rows, main_rows)).all()
        assert len(bank) == len(np.union1d(rows, main_rows))
        summary = read_json(tiny.stage("04_pairing", RANDOM) / "summary.json")
        assert summary["recipe"]["selector"] == "random" and all(summary["invariants"].values())

    # ---- SynC's procedure on the main arm's pool ----------------------------------------------

    def test_the_argmax_control_shares_the_front_end_of_the_main_arm(
        self, tiny: Tiny, monkeypatch: pytest.MonkeyPatch, drawn: list
    ) -> None:
        calls = []
        drawn_before = len(drawn)
        real = frontend.retrieval_prefix
        monkeypatch.setattr(
            frontend, "retrieval_prefix", lambda *a, **k: calls.append(1) or real(*a, **k)
        )
        tiny.run("--stage", "pairing", "--method", ARGMAX)
        # the front end of the render set is computed once
        assert not calls and len(drawn) == drawn_before
        keys = [path.name for path in (tiny.stage("04_pairing") / "front_ends").iterdir()]
        assert len(keys) == 2  # the priority set and the random set
        argmax = pairs_of(tiny, ARGMAX)

        def keyed(pairs: Pairs) -> set[tuple[int, int]]:
            return set(zip(pairs.caption_row.tolist(), pairs.image_row.tolist(), strict=True))

        main = pairs_of(tiny, MAIN)
        kept = Pairs.load(tiny.stage("04_pairing", MAIN) / "first_pass/kept.npz")
        assert keyed(kept) <= keyed(main)  # one picture per caption is a part of the method's pairs
        # the same render set and pool as the main arm: the same render rows, one front end
        rows = {
            arm: np.load(tiny.stage("04_pairing", arm) / "renders.npz") for arm in (MAIN, ARGMAX)
        }
        assert rows[ARGMAX]["caption_row"].tolist() == rows[MAIN]["caption_row"].tolist()
        keys = {
            arm: read_json(tiny.stage("04_pairing", arm) / "front_end.json")["key"]
            for arm in (MAIN, ARGMAX)
        }
        assert keys[ARGMAX] == keys[MAIN]
        # SynC's rule over the same pool: one picture per caption, every caption's best candidate,
        # no flow (no weight, no exit, no search), SynC's count of the best pairs kept
        assert argmax.role is None and len(argmax) == 32 == len(np.unique(argmax.caption_row))
        record = read_json(tiny.stage("04_pairing", ARGMAX) / "pairing.json")["summary"]
        assert record["reuse_weight"] is None and record["reuse_weight_searched"] is False
        assert record["first_flow_pairs"] == tiny_project.TRAIN and record["first_flow_left"] == 0
        assert not (tiny.stage("04_pairing", ARGMAX) / "tradeoff").exists()
        everyone = Pairs.load(tiny.stage("04_pairing", ARGMAX) / "first_pass/pairs.npz")
        assert len(everyone) == tiny_project.TRAIN  # every caption took its best candidate
        assert argmax.score.min() >= np.sort(everyone.score)[tiny_project.TRAIN - 32 - 1]
        gates = read_json(tiny.stage("04_pairing", ARGMAX) / "summary.json")["gates"]
        assert gates["passes"] is True and gates["reuse_weight"] is None
        assert gates["pairs_as_constructed"] == gates["kept_captions"] == 32
        # every render of its set is in the bank: nothing drawn, no device, no rate
        ensure = read_json(tiny.stage("04_pairing", ARGMAX) / "summary.json")["renders"]["ensure"]
        assert (ensure["drawn"], ensure["device"], ensure["images_per_second"]) == (0, "none", None)
        # one picture per caption: the exposure has one row (an arm without roles has one too)
        exposure = read_json(tiny.stage("04_pairing", ARGMAX) / "summary.json")["exposure"]
        assert [row["pictures_per_caption"] for row in exposure["by_pictures_per_caption"]] == [1]

    def test_the_reuse_price_control_shares_the_pool_and_fixes_the_weight_at_zero(
        self, tiny: Tiny, monkeypatch: pytest.MonkeyPatch, drawn: list
    ) -> None:
        calls = []
        drawn_before = len(drawn)
        real = frontend.retrieval_prefix
        monkeypatch.setattr(
            frontend, "retrieval_prefix", lambda *a, **k: calls.append(1) or real(*a, **k)
        )
        tiny.run("--stage", "pairing", "--method", NO_PRICE)
        assert not calls and len(drawn) == drawn_before  # the main arm's front end, no new render
        arm = tiny.stage("04_pairing", NO_PRICE)
        keys = {
            name: read_json(tiny.stage("04_pairing", name) / "front_end.json")["key"]
            for name in (MAIN, NO_PRICE)
        }
        assert keys[NO_PRICE] == keys[MAIN]
        rows = {name: np.load(tiny.stage("04_pairing", name) / "renders.npz") for name in keys}
        assert rows[NO_PRICE]["caption_row"].tolist() == rows[MAIN]["caption_row"].tolist()
        # the weight is 0 and was not searched: no trade-off directory, the record says so
        record = read_json(arm / "pairing.json")["summary"]
        assert record["construction"] == "multi_image_no_reuse"
        assert record["reuse_weight"] == 0.0 and record["reuse_weight_searched"] is False
        assert record["weights_solved"] == []
        assert not (arm / "tradeoff").exists()
        # the rest of the method is shared: own and other pictures, the same retention count
        pairs = pairs_of(tiny, NO_PRICE)
        assert pairs.role is not None and set(np.unique(pairs.role).tolist()) == {
            ROLE_OWN,
            ROLE_OTHER,
        }
        assert (
            record["keep_count"]
            == read_json(tiny.stage("04_pairing", MAIN) / "pairing.json")["summary"]["keep_count"]
        )
        first = Pairs.load(arm / "first_pass/pairs.npz")
        assert len(first) == record["first_flow_pairs"]
        gates = read_json(arm / "summary.json")["gates"]
        assert gates["passes"] is True and gates["reuse_weight"] == 0.0

    # ---- the control arms of the sampling question ---------------------------------------------

    def test_the_related_image_controls_are_the_main_arms_pairs_without_the_later_passes(
        self, tiny: Tiny, monkeypatch: pytest.MonkeyPatch, drawn: list
    ) -> None:
        calls = []
        drawn_before = len(drawn)
        real = frontend.retrieval_prefix
        monkeypatch.setattr(
            frontend, "retrieval_prefix", lambda *a, **k: calls.append(1) or real(*a, **k)
        )
        for arm in (RELATED1, RELATED2):
            tiny.run("--stage", "pairing", "--method", arm)
        assert not calls and len(drawn) == drawn_before  # the main arm's front end, no new render
        main_dir = tiny.stage("04_pairing", MAIN)
        main = pairs_of(tiny, MAIN)
        main_record = read_json(main_dir / "pairing.json")["summary"]

        def keyed(pairs: Pairs) -> set[tuple[int, int]]:
            return set(zip(pairs.caption_row.tolist(), pairs.image_row.tolist(), strict=True))

        main_others = np.bincount(main.caption_row[main.role == ROLE_OTHER], minlength=64)
        assert main_others.max() >= 2  # the main arm gives a later picture on this project
        found = {}
        for arm, count in ((RELATED1, 1), (RELATED2, 2)):
            directory = tiny.stage("04_pairing", arm)
            summary = read_json(directory / "summary.json")
            identity = read_json(directory / "identity.json")
            differing = {
                key
                for key, value in read_json(main_dir / "identity.json").items()
                if identity[key] != value
            }
            assert differing == {"arm", "other_pictures_per_caption"}
            assert identity["other_pictures_per_caption"] == count
            assert summary["other_pictures_rule"]["other_pictures_per_caption"] == count
            assert summary["recipe"]["construction"] == "multi_image"
            # the main arm's pool, render set, first flow, weight, retention and cut
            assert summary["front_end"]["key"] == read_json(main_dir / "front_end.json")["key"]
            assert sha256_file(directory / "renders.npz") == sha256_file(main_dir / "renders.npz")
            for name in ("first_pass/pairs.npz", "first_pass/kept.npz"):
                assert sha256_file(directory / name) == sha256_file(main_dir / name), name
            record = summary["pairing"]
            for name in ("reuse_weight", "cut_score", "min_score", "keep_count", "weights_solved"):
                assert record[name] == main_record[name], name
            assert record["own_pairs"] == main_record["own_pairs"]
            assert summary["renders"]["ensure"]["drawn"] == 0  # no picture is drawn
            assert summary["gates"]["passes"] and all(summary["invariants"].values())
            assert len(summary["invariants"]) == len(
                read_json(main_dir / "summary.json")["invariants"]
            )
            pairs = pairs_of(tiny, arm)
            pairs.validate(tiny_project.TRAIN, tiny_project.TRAIN + RENDERS)
            # the pairs of the main arm, a caption's later pictures of other captions left out
            assert keyed(pairs) <= keyed(main)
            others = np.bincount(pairs.caption_row[pairs.role == ROLE_OTHER], minlength=64)
            np.testing.assert_array_equal(others, np.minimum(main_others, count))
            own = pairs.subset(pairs.role == ROLE_OWN)
            assert keyed(own) == keyed(main.subset(main.role == ROLE_OWN))
            assert len(pairs) == len(main) - int((main_others - others).sum())
            check_dictionary(directory, absent_ok=FULL_ARM_FILES)
            found[arm] = pairs
        assert keyed(found[RELATED1]) < keyed(found[RELATED2]) <= keyed(main)
        assert len(found[RELATED1]) < len(main)

    def test_the_one_image_control_repeats_the_best_pair_and_trains_like_any_arm(
        self, tiny: Tiny, drawn: list
    ) -> None:
        drawn_before = len(drawn)
        tiny.run("--method", ONE_IMAGE)  # its pairing, its fits and its readings
        assert len(drawn) == drawn_before
        directory, main_dir = tiny.stage("04_pairing", ONE_IMAGE), tiny.stage("04_pairing", MAIN)
        main, pairs = pairs_of(tiny, MAIN), pairs_of(tiny, ONE_IMAGE)
        summary, main_summary = (read_json(path / "summary.json") for path in (directory, main_dir))
        identity = read_json(directory / "identity.json")
        differing = {
            key
            for key, value in read_json(main_dir / "identity.json").items()
            if identity[key] != value
        }
        assert differing == {"arm", "construction"} and identity["construction"] == "one_image"
        assert summary["front_end"]["key"] == main_summary["front_end"]["key"]
        assert summary["renders"]["ensure"]["drawn"] == 0
        for name in ("first_pass/pairs.npz", "first_pass/kept.npz", "renders.npz"):
            assert sha256_file(directory / name) == sha256_file(main_dir / name), name
        # the captions of the main arm's pairs, each as often, and one picture per caption: the
        # best pair (the score, then an own picture, then the lower image row)
        np.testing.assert_array_equal(pairs.caption_row, main.caption_row)
        best: dict[int, tuple] = {}
        for row, score, role, image in zip(
            main.caption_row.tolist(),
            main.score.tolist(),
            main.role.tolist(),
            main.image_row.tolist(),
            strict=True,
        ):
            best[row] = min(best.get(row, (-score, role, image)), (-score, role, image))
        assert pairs.image_row.tolist() == [best[row][2] for row in pairs.caption_row.tolist()]
        pairs.validate(tiny_project.TRAIN, tiny_project.TRAIN + RENDERS, repeated=True)
        with pytest.raises(IntegrityError, match="same picture"):
            pairs.validate(tiny_project.TRAIN, tiny_project.TRAIN + RENDERS)
        record, main_record = summary["pairing"], main_summary["pairing"]
        assert record["construction"] == "one_image" and record["pairs"] == main_record["pairs"]
        assert record["pictures_per_caption"] == {"1": 32}
        assert len(main_record["pictures_per_caption"]) > 1
        for name in ("reuse_weight", "cut_score", "keep_count", "captions_with_pairs"):
            assert record[name] == main_record[name], name
        # the method's checks on the pairs before the collapse, and those of the collapse
        assert len(summary["invariants"]) == len(main_summary["invariants"]) + 4
        assert all(summary["invariants"].values()) and summary["gates"]["passes"]
        assert summary["invariants"]["every_caption_has_one_picture"]
        assert summary["other_pictures_rule"] == main_summary["other_pictures_rule"]
        # the captions are sampled as in the main arm: the same exposure rows
        assert summary["exposure"] == main_summary["exposure"]
        check_dictionary(directory, absent_ok=FULL_ARM_FILES)
        # stages 05 and 06 read the repeated pairs: the fit trains the common budget on them
        job = read_json(tiny.stage("05_training", ONE_IMAGE) / "seed_1234/job.json")
        assert job["status"] == "complete" and job["pairs"] == len(pairs) == len(main)
        assert job["windows"][-1]["step"] == 2 * (32 // 4)
        assert tiny.receipt("06_evaluation", ONE_IMAGE)["status"] == "complete"

    # ---- the 100 % arm and the SD1.4 redraw ----------------------------------------------------

    def test_the_full_arm_renders_every_caption_and_draws_only_what_the_bank_lacks(
        self, tiny: Tiny, drawn: list
    ) -> None:
        main_rows = np.load(tiny.stage("04_pairing", MAIN) / "renders.npz")["caption_row"]
        drawn_before = len(drawn)
        everyone = np.arange(tiny_project.TRAIN)
        banked = everyone[bank_of(tiny).covered(everyone)]  # the main and the random arm's renders
        tiny.run("--stage", "pairing", "--method", FULL)
        rows = np.load(tiny.stage("04_pairing", FULL) / "renders.npz")["caption_row"]
        # every caption, once: the pilot and the poorly matched group first, as in the main arm's
        # set
        assert sorted(rows.tolist()) == list(range(tiny_project.TRAIN))
        head = PILOT + 5
        assert rows[:head].tolist() == main_rows[:head].tolist()
        # the bank held the renders of earlier arms: only the captions it lacked are drawn
        flat = [row for call in drawn[drawn_before:] for row in call]
        assert set(main_rows.tolist()) <= set(banked.tolist())
        assert sorted(flat) == sorted(set(everyone.tolist()) - set(banked.tolist()))
        assert len(flat) > 0 and bank_of(tiny).covered(everyone).all()
        summary = read_json(tiny.stage("04_pairing", FULL) / "summary.json")
        assert summary["gates"]["passes"] and summary["pool"]["renders"] == tiny_project.TRAIN
        assert summary["recipe"]["share"] == 1.0 and summary["recipe"]["pilot_size"] == PILOT
        groups = summary["pool"]["priority"]
        assert groups["long_class_captions"] == tiny_project.TRAIN  # the class is every caption
        assert (
            groups["pilot"] + groups["poor_match"] + groups["long_captions"] == tiny_project.TRAIN
        )
        # the analysis of the selection is this arm's: the main recipe's set, served again from
        # stages 02 and 03, is the set the main arm stored
        arm = tiny.stage("04_pairing", FULL)
        analysis = read_json(arm / "metrics/selection_analysis.json")
        assert summary["selection_analysis"] == analysis
        stored = np.load(arm / "metrics/render_gain.npz")
        gain = np.zeros(tiny_project.TRAIN)
        gain[stored["caption_row"]] = stored["gain"].astype(np.float64)
        assert analysis["budget"] == {"share": TINY_SHARE, "renders": RENDERS}
        repair = analysis["orderings"]["repair"]
        assert repair["captions"] == RENDERS and repair["overlap_with_repair"] == 1.0
        # the same set in the same order as the main arm stored: the statistics are equal bit for
        # bit (the fake renders carry no signal, so the total may have either sign)
        total = float(gain.sum())
        share = 100.0 * float(gain[main_rows].sum()) / total if total > 0 else None
        assert repair["captured_pct"] == share
        assert repair["mean_gain"] == float(gain[main_rows].mean())
        assert repair["share_positive"] == float((gain[main_rows] > 0).mean())
        assert analysis["gain"]["total"] == pytest.approx(gain.sum())
        assert set(pd.read_csv(arm / "metrics/captured_curve.csv").ordering) >= {"oracle", "repair"}
        # the random row is the set the random arm's own stage 04 stored (the same function serves
        # both), measured the way the main arm's set is
        random_rows = np.load(tiny.stage("04_pairing", RANDOM) / "renders.npz")["caption_row"]
        chosen = analysis["orderings"]["random_arm"]
        assert chosen["captions"] == len(random_rows) == RENDERS
        assert chosen["captured_pct"] == (
            100.0 * float(gain[random_rows].sum()) / total if total > 0 else None
        )
        assert chosen["mean_gain"] == float(gain[random_rows].mean())
        assert chosen["share_positive"] == float((gain[random_rows] > 0).mean())
        assert chosen["overlap_with_repair"] == float(np.isin(random_rows, main_rows).mean())
        histogram = pd.read_csv(arm / "metrics/gain_hist.csv")
        assert histogram[histogram.set == "selected"].captions.sum() == RENDERS
        for other in (MAIN, RANDOM, NO_RENDERS, NO_PRICE, ARGMAX):  # the others analyse nothing
            summary_of = read_json(tiny.stage("04_pairing", other) / "summary.json")
            assert summary_of["selection_analysis"] is None
        check_dictionary(arm)

    def test_the_redraw_arm_draws_the_main_arms_captions_again_with_sd14_into_its_own_bank(
        self, tiny: Tiny, drawn: list, redrawn: list
    ) -> None:
        flux_before, flux_rows = len(drawn), len(bank_of(tiny))
        tiny.run("--stage", "pairing", "--method", REDRAW)
        # the set to redraw is the main arm's (the same recipe drawn by FLUX)
        main_renders = np.load(tiny.stage("04_pairing", MAIN) / "renders.npz")
        main_rows, main_hashes = main_renders["caption_row"], set(main_renders["sha256"])
        arm = tiny.stage("04_pairing", REDRAW)
        columns = np.load(arm / "renders.npz")
        assert columns["caption_row"].tolist() == main_rows.tolist()  # the same selected set
        # the redraws are render pairs (origin RENDER), as the audit's render stratum needs
        redraw_pairs = pairs_of(tiny, REDRAW)
        assert redraw_pairs.origin.any()
        assert ((redraw_pairs.image_row >= tiny_project.TRAIN) == (redraw_pairs.origin == 1)).all()
        # drawn by the SD1.4 generator, once each, into a bank of its own; FLUX drew nothing more
        assert sorted(row for call in redrawn for row in call) == sorted(main_rows.tolist())
        assert len(drawn) == flux_before and len(bank_of(tiny)) == flux_rows
        redraw_bank = bank_of(tiny, "sd14")
        assert redraw_bank.directory.name == "synthimgcap_coco_sd14redraw"
        assert redraw_bank.directory != bank_of(tiny).directory
        assert redraw_bank.covered(main_rows).all() and len(redraw_bank) == RENDERS
        # the same captions, other pictures: no hash of the redraw is a FLUX render's
        assert not main_hashes & set(columns["sha256"].tolist())
        assert (
            columns["sha256"].tolist()
            == redraw_bank.column("sha256")[redraw_bank.rows_of(main_rows)].tolist()
        )
        # the renderer is in every identity and the redraw has a front end of its own
        identity = read_json(arm / "identity.json")
        assert identity["renderer"] == "sd14" and identity["render"]["renderer"] == "sd14"
        assert (
            identity["render"]["settings"]["base_seed"]
            == load_config(tiny.root / CONFIG).redraw.base_seed
        )
        summary = read_json(arm / "summary.json")
        assert summary["recipe"]["renderer"] == "sd14"
        assert summary["recipe"]["bank_directory"] == "data/raw/synthimgcap_coco_sd14redraw"
        assert summary["gates"]["passes"] and summary["renders"]["renderer"] == "sd14"
        assert summary["renders"]["ensure"]["verified_pictures"] == RENDERS
        keys = {path.name for path in (tiny.stage("04_pairing") / "front_ends").iterdir()}
        main_key = read_json(tiny.stage("04_pairing", MAIN) / "front_end.json")["key"]
        assert summary["front_end"]["key"] != main_key and summary["front_end"]["key"] in keys
        check_dictionary(arm, absent_ok=FULL_ARM_FILES)
        # the arm's feature view holds one row per redraw, image row = pool size + position
        view = FeatureStore.open(arm / layout.FEATURES)
        assert len(view["siglip_image"]) == len(view["clip_global"]) == RENDERS

    # ---- identity refusals, gate R2 and the stage notebooks ------------------------------------

    def test_a_refused_start_leaves_a_finished_stage_complete_and_the_rerun_possible(
        self, tiny: Tiny, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The identity is checked in ``preflight``, before the invocation's receipt exists: the
        refusal must not turn a finished stage into a failed one (which refused every later start
        with FileExistsError and made the downstream stages treat it as unfinished)."""
        pairing = tiny.stage("04_pairing", MAIN)
        before = digests(pairing)
        receipts = {
            ("03_selection", None): tiny.receipt("03_selection", None),
            ("04_pairing", MAIN): tiny.receipt("04_pairing", MAIN),
        }
        with monkeypatch.context() as patch:  # the arm's recipe states another share
            use_arms(patch, arms_that_fit({MAIN: 0.3}))
            with pytest.raises(IntegrityError, match="other inputs or settings"):
                tiny.run("--stage", "pairing", "--method", MAIN, "--resume")
        text = tiny_project.edit_profile(tiny.root, "pilot_size = 8", "pilot_size = 9")
        try:
            with pytest.raises(IntegrityError, match="other inputs or settings"):
                tiny.run("--stage", "selection", "--resume")
        finally:
            (tiny.root / CONFIG).write_text(text, encoding="utf-8")
        for (notebook, method), receipt in receipts.items():
            assert tiny.receipt(notebook, method) == receipt  # nothing written, status complete
            assert tiny.receipt(notebook, method)["status"] == "complete"
        assert digests(pairing) == before  # not a byte of the finished arm was touched
        # downstream stages still find the arm finished, and a rerun with the right settings works
        tiny.run("--method", MAIN)  # every step is complete: all skipped, none refused
        tiny.run("--stage", "pairing", "--method", MAIN, "--resume")  # no FileExistsError

    def test_the_random_seed_belongs_to_the_random_arm_and_not_to_stage_03(
        self, tiny: Tiny
    ) -> None:
        """Only ``repair_random`` draws with ``[selection] random_seed``: another seed is
        refused by that arm's own identity and leaves stage 03 (shared by every priority arm) as it
        is."""
        text = tiny_project.edit_profile(
            tiny.root, "min_r2 = -100.0", "min_r2 = -100.0\nrandom_seed = 5"
        )
        try:
            tiny.run("--stage", "selection", "--resume")  # accepted: not part of its identity
            assert tiny.receipt("03_selection", None)["status"] == "complete"
            with pytest.raises(IntegrityError, match="other inputs or settings"):
                tiny.run("--stage", "pairing", "--method", RANDOM, "--resume")
            assert tiny.receipt("04_pairing", RANDOM)["status"] == "complete"
            tiny.run(
                "--stage", "pairing", "--method", MAIN, "--resume"
            )  # the priority arm: unchanged
        finally:
            (tiny.root / CONFIG).write_text(text, encoding="utf-8")

    def test_a_ridge_that_explains_too_little_of_the_pilot_stops_the_stage(
        self, tiny: Tiny
    ) -> None:
        before = tiny_project.edit_profile(tiny.root, "min_r2 = -100.0", "min_r2 = 0.99")
        try:
            with pytest.raises(IntegrityError, match="explains too little"):
                tiny.run("--stage", "selection", "--resume")
        finally:
            (tiny.root / CONFIG).write_text(before, encoding="utf-8")
        tiny.run("--stage", "selection", "--resume")  # the gate is today's: opened again, it passes

    def test_an_arm_that_reads_an_unfinished_stage_is_refused_before_it_starts(
        self, tiny: Tiny
    ) -> None:
        from caption_curation.context import StageNotReadyError

        ctx = open_context(CONFIG, "pairing", ARGMAX, root=tiny.root)
        # the argmax arm reads the same finished ranking as the main arm: ready (the whole
        # preflight, identity included, runs over its finished stage and writes nothing)
        stage_before = digests(tiny.stage("04_pairing", ARGMAX))
        pairing_stage.preflight(ctx)
        assert digests(tiny.stage("04_pairing", ARGMAX)) == stage_before
        selection = tiny.stage("03_selection") / "receipt.json"
        text = selection.read_text(encoding="utf-8")
        selection.write_text(text.replace('"complete"', '"failed"'), encoding="utf-8")
        try:
            with pytest.raises(StageNotReadyError, match="selection"):
                pairing_stage.preflight(ctx)
        finally:
            selection.write_text(text, encoding="utf-8")

    def test_the_stage_notebooks_run_over_the_finished_records(self, tiny: Tiny) -> None:
        # the notebooks run in a subprocess over the project's own copy of the sources, whose
        # registry holds the real shares: scale them as the in-process tests do
        registry_file = tiny.root / "src/caption_curation/registry.py"
        text = registry_file.read_text(encoding="utf-8")
        for name, selector, share in re.findall(
            r'^(\w+) = SelectionRecipe\("(\w+)", ([0-9.]+)\)$', text, flags=re.MULTILINE
        ):
            scaled = TINY_SHARES.get(float(share), float(share))
            old = f'{name} = SelectionRecipe("{selector}", {share})'
            text = text.replace(old, f'{name} = SelectionRecipe("{selector}", {scaled})')
        registry_file.write_text(text, encoding="utf-8")
        for arguments in (
            ("--stage", "selection", "--resume"),
            ("--stage", "pairing", "--method", MAIN, "--resume"),
            ("--stage", "pairing", "--method", NO_RENDERS, "--resume"),
            ("--stage", "pairing", "--method", ONE_IMAGE, "--resume"),  # the repeated pairs
        ):
            tiny.notebook(*arguments)
        for notebook, method in (
            ("03_selection", None),
            ("04_pairing", MAIN),
            ("04_pairing", NO_RENDERS),
            ("04_pairing", ONE_IMAGE),
        ):
            tiny.executed_code_cells(notebook, method)
