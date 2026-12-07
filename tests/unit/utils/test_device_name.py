"""``env.device_name``: what a device is, for a record of the machine's speed."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from caption_curation.utils import env
from caption_curation.utils.integrity import WarningLog
from caption_curation.utils.io import read_jsonl


def smi(monkeypatch: pytest.MonkeyPatch, output: str | Exception) -> list[list[str]]:
    """Replace nvidia-smi by an answer (or a failure); returns the commands that were run."""
    commands: list[list[str]] = []

    def run(command, **options):
        commands.append(command)
        if isinstance(output, Exception):
            raise output
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(env.subprocess, "run", run)
    return commands


def test_the_cpu_stays_cpu_and_nothing_is_asked(monkeypatch: pytest.MonkeyPatch):
    commands = smi(monkeypatch, "never asked\n")
    assert env.device_name("cpu") == "cpu" and commands == []


def test_a_cuda_device_is_the_gpu_model_nvidia_smi_names_by_index(monkeypatch: pytest.MonkeyPatch):
    commands = smi(monkeypatch, "NVIDIA GeForce RTX 5090\nNVIDIA Other GPU\n")
    assert env.device_name("cuda") == "NVIDIA GeForce RTX 5090"
    assert env.device_name("cuda:0") == "NVIDIA GeForce RTX 5090"
    assert env.device_name("cuda:1") == "NVIDIA Other GPU"
    assert env.device_name("cuda:2") == "cuda:2"  # no such GPU: the name it was given
    assert commands[0][0] == "nvidia-smi"


@pytest.fixture
def warnings_file(tmp_path: Path):
    """The run's ``warnings.jsonl`` the identity warnings go to, and the records it holds."""
    path = tmp_path / "warnings.jsonl"
    WarningLog.bind(path)
    try:
        yield lambda: read_jsonl(path) if path.is_file() else []
    finally:
        WarningLog.bind(None)


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("nvidia-smi"),  # no nvidia-smi on the machine
        subprocess.CalledProcessError(9, "nvidia-smi"),  # a non-zero exit
        subprocess.TimeoutExpired("nvidia-smi", 20),  # the driver stalls
    ],
    ids=["missing", "non-zero exit", "timeout"],
)
def test_a_gpu_that_cannot_be_asked_keeps_the_device_name_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, warnings_file, failure: Exception
):
    smi(monkeypatch, failure)
    assert env.device_name("cuda:0") == "cuda:0"
    [record] = warnings_file()
    assert record["kind"] == "device" and record["device"] == "cuda:0"
    assert "nvidia-smi could not name the GPU" in record["message"]


def test_a_device_that_was_named_or_that_is_not_asked_leaves_no_warning(
    monkeypatch: pytest.MonkeyPatch, warnings_file
):
    smi(monkeypatch, "NVIDIA GeForce RTX 5090\n")
    assert env.device_name("cuda") == "NVIDIA GeForce RTX 5090"
    assert env.device_name("cpu") == "cpu"
    assert env.device_name("cuda:3") == "cuda:3"  # nvidia-smi answered: no such GPU
    assert list(warnings_file()) == []


@pytest.mark.parametrize("device", ["cuda:x", "cuda:-1", "cuda:0:1", "cudax", "cuda:1.5"])
def test_a_malformed_cuda_device_is_an_error_that_names_it(
    monkeypatch: pytest.MonkeyPatch, device: str
):
    commands = smi(monkeypatch, "NVIDIA GeForce RTX 5090\n")
    with pytest.raises(ValueError, match="got " + re.escape(repr(device))):
        env.device_name(device)
    assert commands == []
