"""Stage 07 on a twelve-caption source with real tiny files and a fake judge: one audit of the
source's arms (one judge session, every pair rated once), the panel of an arm, the control's
pairs, the blind export, the start's checks and resume."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from caption_curation.config import FLUX_4B, EngineConfig
from caption_curation.context import RunContext, StageNotReadyError
from caption_curation.stages import audit, audit_judge
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import load_npz, read_json, read_records, save_npz, write_json
from fakes.audit_project import (
    ARM,
    COMPLETE,
    DROPPED,
    NUM_CAPTIONS,
    RENDERED,
    build_audit_project,
    patch_judge,
    rating_of,
)
from fakes.pairs import make_pairs

REDRAW_ARM = "repair_sd14"  # the registered arm that redraws its renders with SD1.4
POOL_ARM = "repair_no_render"  # an audited arm of the pool pictures alone (no renders)


@pytest.fixture
def project(tmp_path, monkeypatch):
    config = build_audit_project(tmp_path)
    engines = patch_judge(monkeypatch)
    return tmp_path, config, engines


def audit_source(project):
    """The one audit of the source: its context (``ctx.output`` is ``07_audit``) and the summary
    of every audited arm."""
    root, config, _ = project
    ctx = RunContext(root, config, "audit")
    return ctx, audit.run(ctx)


def judged(engines):
    return [key for engine in engines for key in engine.judged]


def test_the_audit_of_a_render_arm_writes_its_panel_diversity_ratings_and_export(project):
    ctx, summaries = audit_source(project)
    summary = summaries[ARM]
    directory = ctx.output / ARM
    names = {path.name for path in directory.iterdir()}
    assert {"panel.json", "judge.json", "diversity.json", "summary.json", "human"} <= names
    assert read_json(directory / "data_dictionary.json")
    panel = read_json(directory / "panel.json")
    assert set(panel) == {"sample", "own", "other", "render", "render_own"}
    assert summary["control"] == "sync" and summary["judge"]["control"] == "sync"
    # the render stratum: renders only for the arm, the control's SD pairs of the same captions
    judge = summary["judge"]
    render = judge["strata"]["render"]
    assert render[ARM]["pairs"] == render[ARM]["render_pairs"] == 3
    assert render["sync"]["render_pairs"] == 0 and render["sync"]["pairs"] == 3
    assert set(panel["render"]["caption_rows"]) <= set(RENDERED)
    # the control's pairs are those of the arm's captions (SynC does not keep one of them)
    sample = panel["sample"]
    assert sample["control_pairs"] == len([row for row in sample["caption_rows"] if row != DROPPED])
    # fixed ratings: renders +10 on SynC's pair; the other picture +5 on the own one
    paired = judge["paired"]
    assert paired["render"]["measures"]["overall"]["difference"] == 10.0
    assert paired["other_vs_own"]["measures"]["overall"]["difference"] == 5.0
    assert paired["other_vs_own"]["before"] == "own"
    assert summary["human"]["exported"] > 0
    assert read_json(directory / "summary.json") == summary
    assert read_json(directory / "judge.json") == judge


def test_the_stage_writes_every_audited_arm_beside_the_shared_ratings(project):
    ctx, summaries = audit_source(project)
    assert list(summaries) == list(ctx.config.audit.arms) == ["sync", ARM]
    products = {path.name for path in ctx.output.iterdir()} - {"events.jsonl"}  # the stage's log
    assert products == {"judge", "sync", ARM}
    assert ctx.output == ctx.stage_directory("audit")  # a stage of the source: no arm level


def test_the_diversity_block_is_computed_from_the_pairs_for_the_arm_and_its_control(project):
    ctx, summaries = audit_source(project)
    block = read_json(ctx.output / ARM / "diversity.json")
    assert block == summaries[ARM]["diversity"] and block["control_method"] == "sync"
    arm, control = block["arm"], block["control"]
    assert arm["pairs"] == 18 and arm["captions_with_pairs"] == 12
    assert arm["pictures_per_caption"] == {"1": 6, "2": 6}
    assert arm["unique_render_pictures"] == len(RENDERED)
    assert arm["render_pair_share"] == pytest.approx(4 / 18)
    assert arm["own_pair_share"] == pytest.approx(12 / 18)
    assert control["pairs"] == 11 and control["render_pair_share"] == 0.0
    assert control["reuse"]["max_reuse"] == 1 and control["words"]["js_to_source"] > 0
    assert arm["words"]["js_to_source"] == 0.0  # every caption keeps a pair
    assert arm["concepts"] is None  # no dependency parser in the test project


def test_the_control_has_no_control_block_and_no_render_stratum(project):
    ctx, summaries = audit_source(project)
    summary = summaries["sync"]
    assert summary["control"] is None and summary["diversity"]["control"] is None
    assert set(read_json(ctx.output / "sync" / "panel.json")) == {"sample"}
    assert summary["judge"]["paired"] == {}


def test_one_judge_session_rates_the_pairs_of_all_arms_once(project):
    root, config, engines = project
    _, summaries = audit_source(project)
    assert len(engines) == 1  # one engine start however many arms are audited
    asked = judged(engines)
    assert len(asked) == len(set(asked)) and all(key.startswith("pair:") for key in asked)
    distinct = [summary["judge"]["distinct_pairs"] for summary in summaries.values()]
    # the arm's own SD pairs are SynC's pairs: a pair of two panels is asked once
    assert len(asked) < sum(distinct) and len(asked) >= max(distinct)
    records = list(
        read_records(RunContext(root, config, "audit").stage_directory("audit") / "judge/records")
    )
    assert sorted(record["key"] for record in records) == sorted(asked)
    assert summaries[ARM]["judge"]["methods"][ARM]["invalid"] == 0
    # a pair both arms hold has one rating: the control's sample and the arm's agree on it
    one = summaries[ARM]["judge"]["strata"]["sample"]
    assert one["sync"]["rated"] == one["sync"]["pairs"]


def test_the_panel_of_an_arm_does_not_depend_on_which_other_arms_are_audited(tmp_path, monkeypatch):
    alone = build_audit_project(tmp_path / "alone", arms=(ARM,))
    patch_judge(monkeypatch)
    ctx_alone = RunContext(tmp_path / "alone", alone, "audit")
    audit.run(ctx_alone)
    together = build_audit_project(tmp_path / "together")
    ctx_together = RunContext(tmp_path / "together", together, "audit")
    audit.run(ctx_together)
    assert read_json(ctx_alone.output / ARM / "panel.json") == read_json(
        ctx_together.output / ARM / "panel.json"
    )
    keys = [read_json(c.output / ARM / "key/key.json")["items"] for c in (ctx_alone, ctx_together)]
    assert [item["pair_key"] for item in keys[0]] == [item["pair_key"] for item in keys[1]]


def test_the_human_export_is_blind_and_a_prefix_of_the_rated_panel(project):
    ctx, summaries = audit_source(project)
    directory = ctx.output / ARM
    text = (directory / "human/panel.csv").read_text()
    assert not any(word in text for word in (ARM, "sync", "flux4b", "render"))
    with (directory / "human/panel.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == summaries[ARM]["human"]["exported"]
    assert all((directory / "human" / row["image"]).is_file() for row in rows)
    assert sorted(path.name for path in (directory / "human").iterdir()) == ["images", "panel.csv"]
    key = read_json(directory / "key/key.json")["items"]
    assert any(item["is_render"] for item in key)
    rated = {pair["key"] for pair in read_records(ctx.output / "judge/records")}
    assert {item["pair_key"] for item in key} <= rated  # ratings and human scores share pairs


def test_running_the_stage_again_rates_nothing_new_and_keeps_a_filled_human_panel(project):
    _, _, engines = project
    ctx, first = audit_source(project)
    asked = len(judged(engines))
    csv_path = ctx.output / ARM / "human/panel.csv"
    filled = csv_path.read_text().replace(",,", ",4,", 1)
    csv_path.write_text(filled)
    _, again = audit_source(project)
    assert len(judged(engines)) == asked and len(engines) == 1  # every pair was rated: no engine
    assert csv_path.read_text() == filled
    for arm in first:
        assert again[arm]["judge"]["strata"] == first[arm]["judge"]["strata"]
        assert again[arm]["diversity"] == first[arm]["diversity"]


def test_an_interrupted_audit_continues_with_the_pairs_that_have_no_rating(tmp_path, monkeypatch):
    """The judge dies in the third block; the blocks before it are stored, and the next start asks
    only for the rest."""
    config = build_audit_project(tmp_path, engine=EngineConfig(batch_rows=4))
    calls = []

    def dying(row):
        calls.append(row["key"])
        if len(calls) == 9 and dies:
            raise RuntimeError("the judge died")
        return rating_of(row)

    dies = True

    engines = patch_judge(monkeypatch, judge_fn=dying)
    ctx = RunContext(tmp_path, config, "audit")
    with pytest.raises(RuntimeError, match="the judge died"):
        audit.run(ctx)
    stored = [record["key"] for record in read_records(ctx.output / "judge/records")]
    assert len(stored) == 8 and stored == judged(engines)[:8]  # two whole blocks
    dies = False
    engines.clear()
    summaries = audit.run(ctx)
    again = judged(engines)
    assert len(engines) == 1 and not set(stored) & set(again)
    records = [record["key"] for record in read_records(ctx.output / "judge/records")]
    assert sorted(records) == sorted([*stored, *again]) and len(records) == len(set(records))
    assert summaries[ARM]["judge"]["methods"][ARM]["invalid"] == 0


def test_the_stage_names_what_has_not_completed_or_is_missing(project):
    root, config, _ = project
    ctx = RunContext(root, config, "audit")
    listing = ctx.stage_directory("pairing", ARM) / "renders.npz"
    saved = listing.read_bytes()
    listing.unlink()
    with pytest.raises(IntegrityError, match=r"has no renders\.npz"):
        audit.run(ctx)
    listing.write_bytes(saved)
    write_json(ctx.stage_directory("features_assignment") / "receipt.json", {"status": "stale"})
    with pytest.raises(StageNotReadyError, match=r"--stage features_assignment"):
        audit.run(ctx)


def rewrite_listing(project, **changes):
    """The arm's ``renders.npz`` with some columns replaced."""
    root, config, _ = project
    path = RunContext(root, config, "audit").stage_directory("pairing", ARM) / "renders.npz"
    save_npz(path, **{**load_npz(path), **changes})


def test_a_render_missing_from_the_bank_stops_the_audit_with_a_repair_hint(project):
    rewrite_listing(
        project,
        caption_row=np.asarray([0, 2, 4, 6], dtype=np.int64),
        image_id=np.asarray(["a", "b", "c", "d"]),
        sha256=np.asarray(["a", "b", "c", "d"]),
    )
    with pytest.raises(IntegrityError, match="not in the render bank"):
        audit_source(project)


def test_a_listing_that_differs_from_the_bank_or_the_pairs_stops_the_audit(project):
    rewrite_listing(project, sha256=np.asarray(["0" * 64] * len(RENDERED)))
    with pytest.raises(IntegrityError, match="differ from the render bank"):
        audit_source(project)
    rewrite_listing(project, image_row=np.asarray([12, 13, 14, 20], dtype=np.int64))
    with pytest.raises(IntegrityError, match="does not list its renders"):
        audit_source(project)


def test_the_render_stratum_holds_exactly_the_pairs_the_listing_marks_as_renders(project):
    ctx, summaries = audit_source(project)
    listed = load_npz(ctx.stage_directory("pairing", ARM) / "renders.npz")
    assert listed["image_row"].tolist() == [12, 13, 14, 15]  # after the twelve pool pictures
    render = summaries[ARM]["judge"]["strata"]["render"][ARM]
    sample = summaries[ARM]["judge"]["strata"]["sample"][ARM]
    assert render["pairs"] == render["render_pairs"] == 3
    assert sample["render_pairs"] == len(RENDERED)  # the all-pairs stratum shows them too


def test_an_arm_that_redraws_with_sd14_is_audited_from_its_own_bank(tmp_path, monkeypatch):
    """The renders of such an arm are found in the redraw bank (``PairingRecipe.bank_directory``),
    not in the FLUX bank: the pictures named by the audit are the arm's."""
    import shutil

    from caption_curation.config import SD_14
    from caption_curation.stages.renders import render_bank

    config = build_audit_project(tmp_path, arm=REDRAW_ARM)
    patch_judge(monkeypatch, judge_fn=lambda row: "70")
    flux = config.render.bank_path(tmp_path, config.source.name)
    redraw = config.redraw.bank_path(tmp_path, config.source.name)
    assert flux != redraw
    ctx = RunContext(tmp_path, config, "audit")
    assert render_bank(ctx, SD_14).directory == redraw
    with pytest.raises(IntegrityError, match="not in the render bank"):
        audit.run(ctx)  # the redraw bank does not exist yet: the FLUX bank is not a stand-in
    shutil.move(flux, redraw)
    summaries = audit.run(ctx)
    block = summaries[REDRAW_ARM]["judge"]["strata"]["render"][REDRAW_ARM]
    assert block["pairs"] == block["render_pairs"] == 3 and block["invalid"] == 0
    assert all(
        "sd14redraw" in item["image_path"]
        for item in read_json(ctx.output / REDRAW_ARM / "key/key.json")["items"]
        if item["is_render"]
    )


def test_the_audit_compares_the_pictures_of_the_bank_not_its_encoders(project):
    """The bank is opened with the encoder identity, which only appending and viewing compare:
    a bank that names other encoders is audited all the same (rows, sha256 and paths are read)."""
    from caption_curation.stages.renders import render_bank

    root, config, _ = project
    bank = render_bank(RunContext(root, config, "audit"), FLUX_4B)
    assert bank.identity is not None
    write_json(bank.directory / "encoders.json", {"clip": ["other", "0"], "siglip": ["other", "0"]})
    _, summaries = audit_source(project)
    assert summaries[ARM]["judge"]["strata"]["render"][ARM]["pairs"] == 3


def test_a_start_with_other_judge_settings_is_warned_about_not_mixed_unnoticed(
    tmp_path, monkeypatch
):
    from caption_curation.utils import integrity

    calls = []
    monkeypatch.setattr(integrity, "warn", lambda kind, message, **details: calls.append(kind))
    directory = tmp_path / "judge"
    directory.mkdir()
    audit_judge.record_identity(directory, {"options": {"max_new_tokens": 4096}})  # the first start
    audit_judge.record_identity(directory, {"options": {"max_new_tokens": 4096}})  # same settings
    assert calls == []
    audit_judge.record_identity(directory, {"options": {"max_new_tokens": 2048}})  # other settings
    assert calls == ["audit_identity"]


def test_an_arm_is_compared_with_the_arms_audited_before_it_without_rating_anything_new(
    tmp_path, monkeypatch
):
    """The main arm against the pool-picture arm: the pairs of the arm listed first, over the
    captions both panels hold, from the ratings of the same session."""
    config = build_audit_project(tmp_path, arms=("sync", POOL_ARM, ARM))
    engines = patch_judge(monkeypatch)
    pool = RunContext(tmp_path, config, "pairing", POOL_ARM)
    write_json(pool.output / "receipt.json", COMPLETE)
    rows = list(range(NUM_CAPTIONS))
    make_pairs(rows, rows, [0] * NUM_CAPTIONS).save(  # every caption with one pool picture, no role
        pool.output / "pairs.npz"
    )
    ctx = RunContext(tmp_path, config, "audit")
    summaries = audit.run(ctx)
    assert config.audit.compared_with(ARM) == (POOL_ARM,) and len(engines) == 1
    paired = summaries[ARM]["judge"]["paired"]
    assert {key for key in paired if ":" in key} == {"sample:" + POOL_ARM}  # the pool arm's panel
    assert {"sample", "render", "other_vs_own"} <= set(paired)  # what the arm always had
    assert not [key for key in summaries[POOL_ARM]["judge"]["paired"] if ":" in key]
    against = paired["sample:" + POOL_ARM]
    assert (against["before"], against["after"]) == (POOL_ARM, ARM)
    sample = read_json(ctx.output / ARM / "panel.json")["sample"]["caption_rows"]
    overall = against["measures"]["overall"]
    assert overall["n"] == len(sample)  # the pool arm's panel holds every caption of the project
    # the fake judge: 50 + caption row, 10 more for a render, 5 more for another caption's picture
    arm_mean = {
        row: np.mean(
            [
                50 + row + (10 if row in RENDERED else 0),
                *([50 + row + 5] if row % 2 == 0 else []),
            ]
        )
        for row in sample
    }
    expected = np.mean([arm_mean[row] - (50 + row) for row in sample])
    assert overall["difference"] == pytest.approx(expected)
    assert overall["before_mean"] == pytest.approx(np.mean([50 + row for row in sample]))
    # nothing was rated for the comparison: every pair was asked once, in the one session
    asked = judged(engines)
    assert len(asked) == len(set(asked))
    records = {r["key"] for r in read_records(ctx.output / "judge/records")}
    assert records == set(asked)


# --------------------------------------------------------------------------------------------------
# The start's checks (``preflight``): nothing is written when one fails
# --------------------------------------------------------------------------------------------------


def test_the_audit_starts_when_every_audited_arm_is_evaluated_and_the_pairs_exist(project):
    root, config, _ = project
    audit.preflight(RunContext(root, config, "audit"))


def test_the_audit_refuses_to_start_before_an_audited_arm_is_evaluated(project):
    root, config, engines = project
    ctx = RunContext(root, config, "audit")
    write_json(ctx.stage_directory("evaluation", ARM) / "receipt.json", {"status": "running"})
    with pytest.raises(StageNotReadyError, match=rf"--stage evaluation --method {ARM}"):
        audit.preflight(ctx)
    assert not ctx.output.exists() and not engines  # nothing was written, no judge started


def test_the_audit_refuses_to_start_without_the_controls_pairs(project):
    root, config, _ = project
    ctx = RunContext(root, config, "audit")
    write_json(ctx.stage_directory("features_assignment") / "receipt.json", {"status": "stale"})
    with pytest.raises(StageNotReadyError, match=r"--stage features_assignment"):
        audit.preflight(ctx)
    assert not ctx.output.exists()


def test_a_profile_that_audits_no_arm_has_no_audit_to_start(tmp_path):
    config = build_audit_project(tmp_path, arms=())
    ctx = RunContext(tmp_path, config, "audit")
    with pytest.raises(IntegrityError, match=r"lists no arm in \[audit\] arms"):
        audit.preflight(ctx)
    assert not ctx.output.exists()
