"""Shared fixtures. Model fakes live in ``tests/fakes`` (pytest puts ``src`` and ``tests`` on the
import path, see ``pyproject.toml``)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from fakes.generation import use_seed_only_generators

# Temporary files go to the disk, not to /tmp: on this machine /tmp is a RAM disk (tmpfs, 9.8 GB)
# and one end-to-end test clones the project (about 1.5 GB). The directory is outside the project
# so that a test which creates its own git repository does not sit inside the project's.
_DISK_TMP = Path.home() / ".cache" / "caption-curation" / "pytest-tmp"
_DISK_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(_DISK_TMP)
tempfile.tempdir = str(_DISK_TMP)


@pytest.fixture(autouse=True)
def seed_only_generators(monkeypatch: pytest.MonkeyPatch) -> None:
    """No CUDA generator on CPU: the fake pipeline of the generation runner receives the integer
    seeds. Harmless for tests that never reach the runner."""
    use_seed_only_generators(monkeypatch)
