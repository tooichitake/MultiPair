"""Two torch threads for the unit tests: they run tensors of a few rows, where 16 threads cost more
in synchronisation than the work (one training step of the tiny model takes 1.4 s on 16 threads
and 0.05 s on 2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fakes import viecap_stage
from fakes.figures import draw_small_figures


@pytest.fixture(scope="session", autouse=True)
def few_torch_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def small_figures(monkeypatch):
    draw_small_figures(monkeypatch)  # these tests look at which files are written, not at pixels


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> viecap_stage.Tiny:
    """The tiny project of a ViECap profile (``fakes.viecap_stage.build``)."""
    return viecap_stage.build(tmp_path, monkeypatch)
