"""Building a run context only reads; the directory appears with the first record written."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation import run as runner
from caption_curation.config import ExperimentConfig, load_config
from caption_curation.context import RunContext, run_command
from caption_curation.utils import env
from caption_curation.utils.io import read_json, read_jsonl
from fakes.paths import REPOSITORY, files_under

PROFILE = REPOSITORY / "configs/coco.toml"
VIECAP = REPOSITORY / "configs/coco-viecap.toml"


def test_building_a_run_context_writes_nothing(tmp_path: Path) -> None:
    ctx = RunContext(tmp_path, load_config(PROFILE), "prepare")
    assert ctx.output == tmp_path / "runs" / ctx.config.experiment.study_id / "coco" / "01_prepare"
    ctx.events.close()
    assert files_under(tmp_path) == []


def test_a_dry_run_plans_the_arms_and_leaves_the_run_directory_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "project_root", lambda: tmp_path)
    assert runner.main(["--config", str(PROFILE), "--method", "sync", "--dry-run"]) == 0
    assert "--method sync" in capsys.readouterr().out
    assert files_under(tmp_path) == []


def test_a_started_stage_still_writes_its_events_receipt_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr("caption_curation.context.env.require_disk", lambda *a, **k: {})
    ctx = RunContext(tmp_path, load_config(PROFILE), "prepare")
    with ctx.session():
        ctx.events.append({"event": "probe"})
    assert list(read_jsonl(ctx.output / "events.jsonl")) == [{"event": "probe"}]
    assert (ctx.output / "receipt.json").is_file()
    assert [record["event"] for record in read_jsonl(ctx.output / "invocations.jsonl")] == [
        "start",
        "complete",
    ]
    assert list((ctx.output / "logs").glob("*.log"))


def test_a_failed_stage_keeps_its_traceback_after_a_resume_and_stops_receiving_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from caption_curation.utils.integrity import warn

    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr("caption_curation.context.env.require_disk", lambda *a, **k: {})
    config = load_config(PROFILE)
    ctx = RunContext(tmp_path, config, "prepare")
    with pytest.raises(RuntimeError, match="boom"), ctx.session():
        raise RuntimeError("boom")
    warn("later", "a warning of a later stage of the same process")
    written = ctx.output / "warnings.jsonl"  # may hold the stage's own warnings (no nvidia-smi)
    kinds = [r["kind"] for r in read_jsonl(written)] if written.exists() else []
    assert "later" not in kinds  # the failed stage is not bound any more
    resumed = RunContext(tmp_path, config, "prepare", resume=True)
    with resumed.session():
        pass  # the resume rewrites receipt.json
    failed = [r for r in read_jsonl(ctx.output / "invocations.jsonl") if r["event"] == "failed"]
    assert len(failed) == 1 and "RuntimeError: boom" in failed[0]["error"]
    assert "Traceback" in failed[0]["traceback"] and "boom" in failed[0]["traceback"]


def test_an_evaluation_context_is_one_arm(tmp_path: Path) -> None:
    config = load_config(PROFILE)
    with pytest.raises(ValueError, match="once per method"):
        RunContext(tmp_path, config, "evaluation")
    ctx = RunContext(tmp_path, config, "evaluation", "sync")
    assert ctx.output == ctx.source_directory / "06_evaluation" / "pcmnet" / "sync"
    ctx._write_start_receipt({}, {})
    receipt = read_json(ctx.output / "receipt.json")
    assert receipt["method"] == "sync" and receipt["stage"] == "evaluation"
    assert "unlock_test" not in receipt


def test_the_receipt_names_the_device_the_stage_computes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env, "device_name", lambda device: f"{device} of the test")
    config = load_config(PROFILE)
    ctx = RunContext(tmp_path, config, "evaluation", "sync")
    ctx._write_start_receipt({}, {})
    receipt = read_json(ctx.output / "receipt.json")
    assert receipt["device"] == f"{config.experiment.device} of the test"


def test_messages_that_say_what_to_run_print_the_exact_command(tmp_path: Path) -> None:
    config = load_config(PROFILE)
    ctx = RunContext(tmp_path, config, "training", "sync")
    expected = run_command(config.path, "pairing", "sync")
    assert expected.startswith("python -m caption_curation.run --config ")
    assert expected.endswith("--stage pairing --method sync")
    with pytest.raises(RuntimeError, match="--stage pairing --method sync"):
        ctx.require("pairing", "sync")
    with pytest.raises(RuntimeError, match=r"--stage prepare$"):
        ctx.require("prepare")


def stage_directories(profile: Path, root: Path) -> dict[str, Path]:
    """The directory of every stage of arm ``sync`` under ``profile`` (stage name -> directory)."""
    config = load_config(profile)
    return {
        stage: RunContext(root, config, stage, "sync" if arm else None).output
        for stage, arm in (
            ("prepare", False),
            ("features_assignment", False),
            ("selection", False),
            ("pairing", True),
            ("training", True),
            ("evaluation", True),
            ("audit", False),
        )
    }


def test_the_two_captioners_of_a_source_share_stages_one_to_four(tmp_path: Path) -> None:
    pcmnet, viecap = stage_directories(PROFILE, tmp_path), stage_directories(VIECAP, tmp_path)
    assert load_config(PROFILE).training.captioner != load_config(VIECAP).training.captioner
    for stage in ("prepare", "features_assignment", "selection", "pairing", "audit"):
        assert pcmnet[stage] == viecap[stage], stage
    run = load_config(PROFILE).run_directory(tmp_path)
    assert run == tmp_path / "runs" / load_config(PROFILE).experiment.study_id / "coco"
    assert pcmnet["training"] == run / "05_training" / "pcmnet" / "sync"
    assert viecap["training"] == run / "05_training" / "viecap" / "sync"
    assert pcmnet["evaluation"] == run / "06_evaluation" / "pcmnet" / "sync"
    assert viecap["evaluation"] == run / "06_evaluation" / "viecap" / "sync"


def test_a_stage_that_depends_on_the_captioner_has_a_directory_without_an_arm_too(
    tmp_path: Path,
) -> None:
    """The directory of the stage without a method is the captioner's, the parent of its arms."""
    ctx = RunContext(tmp_path, load_config(VIECAP), "evaluation", "sync")
    run = ctx.source_directory
    assert ctx.stage_directory("evaluation") == run / "06_evaluation" / "viecap"
    assert ctx.stage_directory("training") == run / "05_training" / "viecap"
    assert ctx.stage_directory("pairing") == run / "04_pairing"  # a stage of the source and arm
    assert ctx.stage_directory("pairing", "sync") == run / "04_pairing" / "sync"


def test_a_smoke_profile_has_a_run_tree_of_its_own_and_the_banks_of_its_source(
    tmp_path: Path,
) -> None:
    formal, smoke = load_config(PROFILE), load_config(REPOSITORY / "configs/coco-smoke.toml")
    viecap_smoke = load_config(REPOSITORY / "configs/coco-viecap-smoke.toml")
    assert smoke.run_directory(tmp_path) != formal.run_directory(tmp_path)
    assert smoke.run_directory(tmp_path).name == smoke.experiment.run == "coco-smoke"
    # both smoke captioners share one smoke tree, and never the formal one
    assert viecap_smoke.run_directory(tmp_path) == smoke.run_directory(tmp_path)
    assert smoke.source.name == formal.source.name == "coco"
    for renderer in ("flux4b", "sd14"):
        assert smoke.render_bank_path(tmp_path, renderer) == formal.render_bank_path(
            tmp_path, renderer
        )


def test_the_run_tree_is_named_by_the_run_or_else_by_the_source(tmp_path: Path) -> None:
    config = load_config(PROFILE)
    assert config.experiment.run == "" and config.run_name == config.source.name
    named = replace(config, experiment=replace(config.experiment, run="coco-trial"))
    assert named.run_name == "coco-trial"
    assert named.run_directory(tmp_path) == config.run_directory(tmp_path).with_name("coco-trial")
    assert named.render_bank_path(tmp_path, "flux4b") == config.render_bank_path(
        tmp_path, "flux4b"
    )  # the banks belong to the data source, not to the run


@pytest.mark.parametrize("run", ["a/b", "..", ".", "a\\b"])
def test_the_run_name_is_one_directory(run: str) -> None:
    with pytest.raises(ValueError, match="one directory"):
        ExperimentConfig(run=run)


def started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config, stage: str, method=None, **kw):
    """The context of ``stage`` after one complete invocation (no disk check, no real work)."""
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr("caption_curation.context.env.require_disk", lambda *a, **k: {})
    ctx = RunContext(tmp_path, config, stage, method, **kw)
    with ctx.session():
        pass
    return ctx


def test_the_receipt_of_a_stage_names_the_identity_its_products_depend_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stages 01-04 are shared by the two captioners of a source (the shared identity); the
    stages of one captioner and the audit carry the whole identity."""
    config = load_config(PROFILE)
    assert config.shared_identity != config.identity
    for stage, method, expected in (
        ("prepare", None, config.shared_identity),
        ("features_assignment", None, config.shared_identity),
        ("selection", None, config.shared_identity),
        ("pairing", "repair", config.shared_identity),
        ("training", "sync", config.identity),
        ("evaluation", "sync", config.identity),
        ("audit", None, config.identity),
    ):
        ctx = started(tmp_path, monkeypatch, config, stage, method)
        assert read_json(ctx.output / "receipt.json")["config_identity"] == expected, stage


def configuration_warnings(ctx: RunContext) -> list[dict]:
    path = ctx.output / "warnings.jsonl"
    if not path.exists():
        return []
    return [row for row in read_jsonl(path) if row["kind"] == "configuration"]


def test_the_other_captioners_profile_enters_a_shared_stage_without_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started(tmp_path, monkeypatch, load_config(PROFILE), "prepare")
    other = started(tmp_path, monkeypatch, load_config(VIECAP), "prepare", resume=True)
    assert configuration_warnings(other) == []


def test_a_profile_that_changes_what_a_shared_stage_produces_does_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(PROFILE)
    started(tmp_path, monkeypatch, config, "prepare")
    changed_selection = replace(config, selection=replace(config.selection, pilot_size=4000))
    again = started(tmp_path, monkeypatch, changed_selection, "prepare", resume=True)
    assert len(configuration_warnings(again)) == 1


def producer_warnings(ctx: RunContext) -> list[dict]:
    path = ctx.output / "warnings.jsonl"
    return [row for row in read_jsonl(path) if row["kind"] == "producer"] if path.exists() else []


def read_finished_pairing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, made_by, read_by
) -> RunContext:
    """Stage 05 of ``read_by`` after it read twice the finished ``04_pairing/sync`` that
    ``made_by`` produced in the same run tree."""
    started(tmp_path, monkeypatch, made_by, "pairing", "sync")
    ctx = RunContext(tmp_path, read_by, "training", "sync")
    monkeypatch.setattr("caption_curation.context.env.require_disk", lambda *a, **k: {})
    with ctx.session():
        ctx.require("pairing", "sync")
        ctx.require("pairing", "sync")
    return ctx


def test_a_producer_made_under_other_selection_settings_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ViECap profile finds ``04_pairing`` finished and reads it, whatever settings made it;
    this is the only place a consumer looks at its producer's receipt."""
    pcmnet, viecap = load_config(PROFILE), load_config(VIECAP)
    edited = replace(viecap, selection=replace(viecap.selection, poor_match_share=0.1))
    ctx = read_finished_pairing(tmp_path, monkeypatch, pcmnet, edited)
    warned = producer_warnings(ctx)
    assert len(warned) == 1, warned  # one warning for the two reads
    assert warned[0]["expected"] == pcmnet.shared_identity != edited.shared_identity
    assert warned[0]["actual"] == edited.shared_identity
    assert "Stage pairing --method sync was produced under another" in warned[0]["message"]


def test_a_producer_made_under_the_same_pipeline_settings_does_not_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other captioner differs in stages 05 and 06 only, and a host key changes nothing."""
    pcmnet, viecap = load_config(PROFILE), load_config(VIECAP)
    moved = replace(viecap, models=replace(viecap.models, cache_directory="elsewhere/huggingface"))
    ctx = read_finished_pairing(tmp_path, monkeypatch, pcmnet, moved)
    assert producer_warnings(ctx) == []
