"""Fits side by side: at most ``width`` children at once, and a failed child stops the others."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from caption_curation.stages import training_fits
from caption_curation.utils.io import read_json, write_json
from fakes.paths import CONFIGS

CHILD = """
import sys, time, pathlib
seed, directory, mode = int(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
directory.mkdir(parents=True, exist_ok=True)
(directory / "started").write_text(str(time.time()))
time.sleep(float(sys.argv[4]))
if mode == "fail" and seed == 2:
    sys.exit(3)
(directory / "job.json").write_text("{}")
(directory / "ended").write_text(str(time.time()))
"""


def fake_children(monkeypatch: pytest.MonkeyPatch, mode: str, seconds: float) -> None:
    monkeypatch.setattr(training_fits, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(
        training_fits,
        "child_command",
        lambda config, root, method, seed: [
            sys.executable,
            "-c",
            CHILD,
            str(seed),
            str(root / f"seed_{seed}"),
            mode,
            str(seconds),
        ],
    )


def run(root: Path, seeds: list[int], width: int) -> None:
    training_fits.run_concurrent(
        config_path="c.toml",
        root=root,
        method="m",
        seeds=seeds,
        width=width,
        log_directory=root / "logs",
    )


def span(directory: Path) -> tuple[float, float]:
    return float((directory / "started").read_text()), float((directory / "ended").read_text())


def test_at_most_width_fits_run_at_once_and_all_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_children(monkeypatch, "ok", 0.6)
    run(tmp_path, [1, 2, 3], 2)
    spans = [span(tmp_path / f"seed_{seed}") for seed in (1, 2, 3)]
    assert all((tmp_path / f"seed_{seed}" / "job.json").is_file() for seed in (1, 2, 3))
    assert spans[2][0] >= min(spans[0][1], spans[1][1]) - 0.01  # the third waited for a free slot
    assert spans[1][0] < spans[0][1]  # the first two overlapped


def test_a_failed_fit_stops_the_others_and_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_children(monkeypatch, "fail", 0.3)
    started = time.time()
    with pytest.raises(RuntimeError, match="2: 3"):
        run(tmp_path, [1, 2], 2)
    assert time.time() - started < 10


SIGNAL_CHILD = """
import pathlib, signal, sys, time
seed, directory = int(sys.argv[1]), pathlib.Path(sys.argv[2])
directory.mkdir(parents=True, exist_ok=True)

def on_term(signum, frame):
    with open(directory / "signals", "a") as handle:
        handle.write("T")
    time.sleep(1.0 if seed == 3 else 0.0)  # seed 3 is slow to checkpoint, seed 1 stops at once
    sys.exit(143)

signal.signal(signal.SIGTERM, on_term)
(directory / "ready").write_text("1")
if seed == 2:
    for _ in range(500):  # the failing fit waits until both others have their handler
        if all((directory.parent / f"seed_{other}" / "ready").exists() for other in (1, 3)):
            break
        time.sleep(0.02)
    sys.exit(3)
time.sleep(30)
"""


def test_a_stopping_fit_gets_one_stop_signal_even_when_others_exit_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second SIGTERM makes a fit stop before its checkpoint (``StopRequest``); the fits that
    exit nonzero because they were stopped must not make the stage signal the rest again."""
    monkeypatch.setattr(training_fits, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(
        training_fits,
        "child_command",
        lambda config, root, method, seed: [
            sys.executable,
            "-c",
            SIGNAL_CHILD,
            str(seed),
            str(root / f"seed_{seed}"),
        ],
    )
    with pytest.raises(RuntimeError, match="failed or were stopped"):
        run(tmp_path, [1, 2, 3], 3)
    assert (tmp_path / "seed_1" / "signals").read_text() == "T"
    assert (tmp_path / "seed_3" / "signals").read_text() == "T"


STAGE_SCRIPT = """
import os, signal, sys, threading
from pathlib import Path
from caption_curation.stages import training_fits
from caption_curation.utils.io import read_json, write_json

root = Path(sys.argv[1])
training_fits.POLL_SECONDS = 0.05
training_fits.child_command = lambda config, root_, method, seed: [
    sys.executable, "-c", sys.argv[2], str(seed), str(root / f"seed_{seed}")
]
threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
try:
    training_fits.run_concurrent(
        config_path="c.toml", root=root, method="m", seeds=[1, 2],
        width=2, log_directory=root / "logs",
    )
except KeyboardInterrupt:
    sys.exit(7)
"""

TERM_CHILD = """
import pathlib, signal, sys, time
directory = pathlib.Path(sys.argv[2])
directory.mkdir(parents=True, exist_ok=True)

def on_term(signum, frame):
    (directory / "signals").write_text("T")
    sys.exit(143)

signal.signal(signal.SIGTERM, on_term)
time.sleep(30)
"""


def test_a_sigterm_of_the_stage_is_forwarded_to_the_fits(tmp_path: Path) -> None:
    """The stage process is killed by SIGTERM (``kill <pid>``): the fits are asked to stop at a
    committed step instead of running on without their parent."""
    result = subprocess.run(
        [sys.executable, "-c", STAGE_SCRIPT, str(tmp_path), TERM_CHILD],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 7, result.stderr
    for seed in (1, 2):
        assert (tmp_path / f"seed_{seed}" / "signals").read_text() == "T"


def test_the_child_command_names_the_method_and_one_seed() -> None:
    command = training_fits.child_command("c.toml", Path("/r"), "sync", 1235)
    arguments = dict(zip(command[3::2], command[4::2], strict=True))
    assert arguments == {
        "--config": "c.toml",
        "--root": "/r",
        "--method": "sync",
        "--seed": "1235",
    }


def test_a_child_trains_the_fit_of_its_seed_with_the_kit_of_the_profiles_captioner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every formal fit of both captioners runs through ``main`` (``concurrent_fits`` is 3): it
    opens the arm's training context, builds the kit of the profile's captioner and trains the
    one seed into the fit directory the stage reads back."""
    from caption_curation.stages import layout
    from fakes import viecap_stage

    tiny = viecap_stage.build(tmp_path, monkeypatch)
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(tmp_path))  # ``main`` sets it; restored after
    ctx = tiny.context("sync")
    opened = []

    def open_context(config, stage, method, *, resume, root):
        opened.append((stage, method, resume, root))
        return ctx

    monkeypatch.setattr(training_fits, "open_context", open_context)
    argv = ["--config", "c.toml", "--root", str(tmp_path), "--method", "sync", "--seed", "1234"]
    assert training_fits.main(argv) == 0
    assert opened == [("training", "sync", True, tmp_path)]
    job = read_json(layout.fit_dir(ctx, "sync", 1234) / "job.json")
    assert (job["status"], job["captioner"], job["seed"]) == ("complete", "viecap", 1234)
    assert not layout.fit_dir(ctx, "sync", 1235).exists()  # one fit per child
    assert training_fits.main(argv) == 0  # a finished fit is read back, not trained again


def test_the_stage_hands_the_unfinished_seeds_to_the_children_at_the_configured_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    from caption_curation.context import RunContext
    from caption_curation.stages import training as training_stage
    from caption_curation.stages.captioner_viecap import ViecapStage
    from fakes import viecap_stage

    tiny = viecap_stage.build(tmp_path, monkeypatch)
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(tmp_path))  # ``main`` sets it; restored after
    config = dataclasses.replace(
        tiny.config,
        training=dataclasses.replace(tiny.config.training, seeds=(1234, 1235), concurrent_fits=2),
    )
    ctx = RunContext(tmp_path, config, "training", "sync")
    monkeypatch.setattr(training_fits, "open_context", lambda *args, **kwargs: ctx)
    base = ["--config", "c.toml", "--root", str(tmp_path), "--method", "sync"]
    assert training_fits.main([*base, "--seed", "1234"]) == 0  # seed 1234 is finished
    started = []
    monkeypatch.setattr(
        training_stage, "run_concurrent", lambda **arguments: started.append(arguments)
    )
    # The captioner of the profile allows no side by side fits (the ViECap stage: one at a time):
    # the machine's width of 2 is cut to 1 and the children are not started.
    assert ViecapStage.max_concurrent_fits == 1
    monkeypatch.setattr(ViecapStage, "max_concurrent_fits", None)  # now the machine decides
    summary = training_stage.run(ctx)  # the spy trains nothing: the stage trains seed 1235 itself
    assert [(call["method"], call["seeds"], call["width"]) for call in started] == [
        ("sync", [1235], 2)
    ]
    assert started[0]["log_directory"] == ctx.output / "logs"
    assert list(summary["fits"]) == ["1234", "1235"]


def test_a_captioner_that_allows_one_fit_at_a_time_trains_the_seeds_in_the_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    from caption_curation.context import RunContext
    from caption_curation.stages import training as training_stage
    from fakes import viecap_stage

    tiny = viecap_stage.build(tmp_path, monkeypatch)
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(tmp_path))
    config = dataclasses.replace(
        tiny.config,
        training=dataclasses.replace(tiny.config.training, seeds=(1234, 1235), concurrent_fits=3),
    )
    ctx = RunContext(tmp_path, config, "training", "sync")
    started = []
    monkeypatch.setattr(
        training_stage, "run_concurrent", lambda **arguments: started.append(arguments)
    )
    summary = training_stage.run(ctx)
    assert started == []  # the machine says 3, the ViECap stage says 1
    assert list(summary["fits"]) == ["1234", "1235"]


def test_the_child_command_still_names_the_module_the_leftover_check_looks_for() -> None:
    command = training_fits.child_command("c.toml", Path("/r"), "sync", 1234)
    assert command[1:3] == ["-m", "caption_curation.stages.training_fits"]
    script = (CONFIGS.parent / "tools" / "run_in_cgroup.sh").read_text(encoding="utf-8")
    assert "caption_curation.stages.training_fits" in script


def test_a_finished_fit_of_another_protocol_record_stops_the_stage_before_anything_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record was replaced (or the fit was trained as a smoke fit) after seed 1234 finished:
    the stage must not read that fit back under the new record's hash, and trains no other seed
    beside it."""
    import dataclasses

    from caption_curation.context import RunContext
    from caption_curation.stages import layout
    from caption_curation.stages import training as training_stage
    from caption_curation.utils.integrity import IntegrityError
    from fakes import viecap_stage

    tiny = viecap_stage.build(tmp_path, monkeypatch)
    config = dataclasses.replace(
        tiny.config,
        training=dataclasses.replace(tiny.config.training, seeds=(1234, 1235), concurrent_fits=1),
    )
    ctx = RunContext(tmp_path, config, "training", "sync")
    monkeypatch.setattr(training_fits, "open_context", lambda *args, **kwargs: ctx)
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(tmp_path))
    base = ["--config", "c.toml", "--root", str(tmp_path), "--method", "sync", "--seed", "1234"]
    assert training_fits.main(base) == 0  # a smoke fit: protocol_sha256 null
    assert read_json(layout.fit_dir(ctx, "sync", 1234) / "job.json")["protocol_sha256"] is None
    monkeypatch.setattr(training_stage, "require_protocol", lambda ctx: "new-record")
    with pytest.raises(IntegrityError, match=r"seeds \[1234\].*another protocol record") as error:
        training_stage.run(ctx)
    assert str(layout.fit_dir(ctx, "sync", 1234)) in str(error.value.repair)
    assert "Retrain them" in str(error.value.repair)
    assert not layout.fit_dir(ctx, "sync", 1235).exists()  # nothing else was started
    # the fit's own record is the one in force: the stage goes on and trains the other seed
    path = layout.fit_dir(ctx, "sync", 1234) / "job.json"
    write_json(path, {**read_json(path), "protocol_sha256": "new-record"})
    summary = training_stage.run(ctx)
    assert summary["protocol_sha256"] == "new-record" and list(summary["fits"]) == ["1234", "1235"]
    assert read_json(layout.fit_dir(ctx, "sync", 1235) / "job.json")["protocol_sha256"] == (
        "new-record"
    )
