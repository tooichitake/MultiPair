"""The run plan and the runner command line: the steps of the arms, source stages once, what the
runner refuses before any receipt is written."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation import context, registry, run
from caption_curation.config import load_config
from caption_curation.config import run as config_run
from caption_curation.context import RunContext
from caption_curation.run import plan
from caption_curation.utils.io import write_json
from fakes.paths import CONFIGS, PROFILES, REPOSITORY
from fakes.profiles import RENDER_ARMS, changed, coco


def test_plan_runs_the_arms_one_after_the_other() -> None:
    config = load_config(REPOSITORY / "configs/coco.toml")
    steps = plan(config, ["sync", "pcmnet"])
    # the source stages come first and once; the arms follow, each with its own stages
    assert steps[:2] == [("prepare", None), ("features_assignment", None)]
    assert steps[2:] == [
        ("training", "sync"),
        ("evaluation", "sync"),
        ("training", "pcmnet"),
        ("evaluation", "pcmnet"),
    ]  # no audit: it needs every arm of [audit] arms, and the main arm is not in the plan


def test_the_audit_comes_once_and_last_when_the_plan_trains_every_audited_arm() -> None:
    """The audit is a stage of the source: after the evaluation of every arm, not after each."""
    config = coco()
    assert config.audit.arms == ("sync", "pcmnet", "repair")
    steps = run.plan(config, ["sync", "pcmnet", "repair"])
    assert steps[-1] == ("audit", None) and [stage for stage, _ in steps].count("audit") == 1
    assert steps.index(("evaluation", "repair")) < steps.index(("audit", None))
    assert not [step for step in steps if step[0] == "audit" and step[1] is not None]
    # whatever the order of the arms in the plan, and with further arms
    steps = run.plan(config, ["repair", "repair_all", "pcmnet", "sync"])
    assert steps[-1] == ("audit", None) and steps.count(("audit", None)) == 1
    # an invocation that does not name every audited arm ends before the audit
    assert ("audit", None) not in run.plan(config, ["repair"])
    assert ("audit", None) not in run.plan(config, ["sync", "pcmnet", "repair_all"])
    # the default plan trains all the profile's arms, so it audits
    assert run.plan(config)[-1] == ("audit", None)


@pytest.mark.parametrize("arm", RENDER_ARMS)
def test_the_plan_of_a_render_arm_is_its_own_chain_and_nothing_of_another_arm(arm: str) -> None:
    """One arm, one flow: the source stages once, the arm's pairing, then its own training and
    evaluation. No step names an arm that was not asked for, and none waits for all arms."""
    steps = run.plan(coco(), [arm])
    assert {method for _, method in steps} == {None, arm}
    assert [stage for stage, method in steps if method == arm] == [
        "pairing",
        "training",
        "evaluation",
    ]
    source = [stage for stage, method in steps if method is None]
    needs_selection = "selection" in registry.method_spec(arm).stages
    assert source == ["prepare", "features_assignment", *(["selection"] * needs_selection)]
    assert len(steps) == len(set(steps))


def test_a_baseline_needs_neither_the_selection_nor_the_pairing_stage() -> None:
    steps = run.plan(coco(), ["sync"])
    assert steps[:2] == [("prepare", None), ("features_assignment", None)]
    assert not {stage for stage, _ in steps} & {"selection", "pairing"}
    assert steps[2:] == [("training", "sync"), ("evaluation", "sync")]


def test_a_random_selection_needs_no_stage_03() -> None:
    steps = run.plan(coco(), ["repair_random"])
    assert ("selection", None) not in steps and ("pairing", "repair_random") in steps
    assert run.plan(coco(), ["repair"])[2] == ("selection", None)


def test_requested_arms_follow_one_another_and_share_the_source_stages() -> None:
    steps = run.plan(coco(), ["repair", "sync"])
    assert steps[:4] == [
        ("prepare", None),
        ("features_assignment", None),
        ("selection", None),
        ("pairing", "repair"),
    ]
    assert next(stage for stage, method in steps if method == "sync") == "training"
    # an arm requested after the arm that reads it still gets its own stages at its own turn
    steps = run.plan(coco(), ["repair_random", "repair"])
    assert steps.index(("pairing", "repair_random")) < steps.index(("training", "repair"))
    assert len(steps) == len(set(steps))


def test_the_default_arms_are_the_configured_training_methods() -> None:
    config = changed(coco(), "training", methods=("flow", "sync"))
    assert [step for step in run.plan(config) if step[0] == "training"] == [
        ("training", "flow"),
        ("training", "sync"),
    ]


def test_the_audit_step_follows_the_configuration() -> None:
    config = changed(coco(), "audit", arms=("sync",))
    assert run.plan(config, ["sync", "flow"])[-1] == ("audit", None)
    assert ("audit", None) not in run.plan(config, ["flow"])
    assert ("audit", None) not in run.plan(changed(coco(), "audit", arms=()), ["sync"])  # no audit


def test_a_method_stage_is_planned_once_per_arm_and_a_source_stage_once() -> None:
    assert run.explicit_steps("training", ["sync", "flow", "sync"]) == [
        ("training", "sync"),
        ("training", "flow"),
    ]
    assert run.explicit_steps("selection", ["sync", "flow"]) == [("selection", None)]
    assert run.explicit_steps("audit", None) == [("audit", None)]  # a source stage: once
    assert run.explicit_steps("evaluation", None) == []


# --------------------------------------------------------------------------------------------------
# The runner command line
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``run.main`` on a copy of the COCO profile whose runs go to ``tmp_path``; it records every
    step that would start instead of running it: (stage, method, resume)."""
    monkeypatch.chdir(REPOSITORY)
    profile = tmp_path / "profile.toml"
    runs = tmp_path / "runs"
    monkeypatch.setattr(config_run, "RUNS_DIRECTORY", str(runs))
    profile.write_text(f'extends = "{CONFIGS / "coco.toml"}"\n', encoding="utf-8")
    started: list[tuple[str, str | None, bool]] = []
    monkeypatch.setattr(
        run, "run_step", lambda ctx, *, engine: started.append((ctx.stage, ctx.method, ctx.resume))
    )

    def invoke(*arguments: str) -> list[tuple[str, str | None, bool]]:
        started.clear()
        run.main(["--config", str(profile), *arguments])
        return list(started)

    def mark_complete(stage: str, method: str | None = None) -> None:
        ctx = RunContext(REPOSITORY, load_config(profile), stage, method)
        assert ctx.output.is_relative_to(runs)
        write_json(ctx.output / "receipt.json", {"status": "complete"})

    invoke.mark_complete = mark_complete
    invoke.profile = profile
    return invoke


def test_the_runner_runs_the_arm_stage_by_stage(runner) -> None:
    started = runner("--method", "sync")
    assert started == [
        ("prepare", None, False),
        ("features_assignment", None, False),
        ("training", "sync", False),
        ("evaluation", "sync", False),
    ]


def test_the_runner_audits_once_after_the_last_audited_arm(runner) -> None:
    started = runner("--method", "sync", "--method", "pcmnet", "--method", "repair")
    assert started[-1] == ("audit", None, False)
    assert [stage for stage, _, _ in started].count("audit") == 1
    runner.mark_complete("audit")
    assert ("audit", None, False) not in runner(
        "--method", "sync", "--method", "pcmnet", "--method", "repair"
    )
    assert runner("--stage", "audit", "--resume") == [("audit", None, True)]  # the audit alone


def test_finished_steps_are_skipped_and_an_explicit_one_needs_resume(runner) -> None:
    for stage, method in (
        ("prepare", None),
        ("features_assignment", None),
        ("training", "sync"),
        ("evaluation", "sync"),
    ):
        runner.mark_complete(stage, method)
    assert runner("--method", "sync") == []  # nothing to redo
    with pytest.raises(FileExistsError, match=r"--stage evaluation --method sync --resume"):
        runner("--stage", "evaluation", "--method", "sync")
    assert runner("--stage", "evaluation", "--method", "sync", "--resume") == [
        ("evaluation", "sync", True)  # the stage reads what its fits stored once more
    ]


def test_a_source_stage_named_for_several_arms_runs_once(runner) -> None:
    assert runner("--stage", "prepare", "--method", "sync", "--method", "flow") == [
        ("prepare", None, False)
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ("--stage", "training"),  # a method stage needs its arm
        ("--stage", "evaluation"),
        ("--method", "no_such_arm"),
        ("--unlock-test", "--stage", "evaluation", "--method", "sync"),  # the flag is gone
        ("--stage", "pairing", "--method", "sync"),  # sync has no stage-04 step
        ("--stage", "pairing", "--method", "flow"),
    ],
)
def test_the_runner_refuses_what_it_cannot_plan(runner, arguments: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as stop:
        runner(*arguments)
    assert stop.value.code == 2


def test_an_invalid_stage_and_arm_pair_is_refused_before_any_receipt_is_written(
    runner, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stop:
        runner("--stage", "pairing", "--method", "sync")
    assert stop.value.code == 2
    assert "sync has no pairing step" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # the same for a dry run
        runner("--stage", "pairing", "--method", "sync", "--dry-run")
    assert not (tmp_path / "runs").exists()  # nothing was created


def test_an_evaluation_or_training_without_its_inputs_stops_before_the_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The stage's preflight runs before the invocation starts: nothing is written, so the next
    start is not refused for an unfinished attempt."""
    from caption_curation.utils.integrity import IntegrityError

    started: list[str] = []
    monkeypatch.setattr(run, "run_python", lambda ctx: started.append(ctx.stage))
    for stage in ("evaluation", "training"):
        ctx = RunContext(tmp_path, coco(), stage, "sync")
        with pytest.raises((IntegrityError, context.StageNotReadyError)):
            run.run_step(ctx, engine="python")
        assert not ctx.output.exists() and not started


def test_a_dry_run_prints_the_steps_with_their_arms(runner, capsys: pytest.CaptureFixture) -> None:
    assert runner("--method", "sync", "--dry-run") == []
    assert "06_evaluation --method sync" in capsys.readouterr().out.splitlines()


def test_a_dry_run_lists_the_audit_once_and_last(runner, capsys: pytest.CaptureFixture) -> None:
    assert runner("--method", "sync", "--method", "pcmnet", "--method", "repair", "--dry-run") == []
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("07_audit") == 1 and lines[-1] == "07_audit"
    assert not [line for line in lines if line.startswith("07_audit --method")]


def test_a_failing_step_stops_the_plan(runner, monkeypatch: pytest.MonkeyPatch) -> None:
    """A step that raises ends the run with its error (a non-zero exit) and starts no later step."""
    from caption_curation.utils.integrity import IntegrityError

    started: list[str] = []

    def failing(ctx: RunContext, *, engine: str) -> None:
        started.append(ctx.stage)
        if ctx.stage == "evaluation":
            raise IntegrityError("stage 06 runs after its stage 05", repair="train the arm")

    monkeypatch.setattr(run, "run_step", failing)
    with pytest.raises(IntegrityError, match="runs after its stage 05"):
        run.main(
            [
                *("--config", str(runner.profile), "--stage", "evaluation"),
                *("--method", "sync", "--method", "flow"),
            ]
        )
    assert started == ["evaluation"]  # the second arm's evaluation does not start


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.name)
def test_smoke_profiles_are_named_by_their_files(path: Path) -> None:
    """``-smoke`` profiles are smoke (they train a short fit that is not a result), the others are
    formal."""
    assert load_config(path).experiment.smoke == path.stem.endswith("-smoke"), path.name
