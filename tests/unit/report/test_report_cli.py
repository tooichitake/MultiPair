"""The command line: the two modes and what it refuses."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.report import cli


def test_a_report_is_formal_or_smoke_not_both_and_not_neither(tmp_path: Path) -> None:
    common = ["--inputs", str(tmp_path), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        cli.main(common)
    with pytest.raises(SystemExit):
        cli.main(["--smoke", "--protocol", "protocols/r22-protocol.json", *common])


def test_a_smoke_report_needs_a_profile(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--smoke", "--inputs", str(tmp_path), "--out", str(tmp_path / "out")])


def test_the_inputs_folder_and_the_output_are_required() -> None:
    with pytest.raises(SystemExit):
        cli.main(["--smoke", "--profile", "configs/coco-smoke.toml"])
    arguments = cli.parser().parse_args(
        ["--smoke", "--profile", "a.toml", "--profile", "b.toml", "--inputs", "in", "--out", "out"]
    )
    assert arguments.smoke and arguments.profile == [Path("a.toml"), Path("b.toml")]
    assert arguments.protocol == [] and arguments.inputs == Path("in")


def test_a_record_that_is_missing_ends_the_command_with_the_way_out_and_a_failure_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import shutil

    from caption_curation.report.macros import MACROS
    from fakes.paths import REPOSITORY
    from fakes.report_inputs import write_inputs

    root = tmp_path / "project"  # a project with the profiles and no run tree
    shutil.copytree(
        REPOSITORY / "configs", root / "configs", ignore=shutil.ignore_patterns("machine.toml")
    )
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(root))
    inputs = write_inputs(root, tmp_path / "inputs", MACROS)
    arguments = ["--smoke", "--profile", "configs/coco-smoke.toml", "--inputs", str(inputs)]
    with caplog.at_level("ERROR", logger="caption_curation.report"):
        code = cli.main([*arguments, "--out", str(tmp_path / "out")])
    assert code == 1 and not (tmp_path / "out").exists()
    assert "of stage evaluation does not exist" in caplog.text
    assert "--config configs/coco-smoke.toml --method sync --stage evaluation" in caplog.text
