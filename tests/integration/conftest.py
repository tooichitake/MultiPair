"""Integration tests that build on each other, and the threads they run with.

Incremental classes: after a failed step the later steps of the same class are expected to fail
(they read what the earlier steps wrote), so they are reported as expected failures that name the
first failed step instead of as new, misleading errors. Mark such a class
``@pytest.mark.incremental`` (the recipe of the pytest documentation).

Threads: the tiny CPU runs do better with few threads (see ``few_threads``). The process also
uses numpy's BLAS, whose threads are fixed when numpy is imported; to keep them down as well
start the run with ``OPENBLAS_NUM_THREADS=4`` (measured: user CPU time 14 min against 2.6 min,
wall time 145 s against 110 s)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from caption_curation.render.draw import render_generation
from caption_curation.stages import renders
from caption_curation.vlm.engine import VLMEngine
from fakes import pipeline as fakes
from fakes.renders import FakeGenerate
from integration import render_project, tiny_project
from integration.tiny_project import THREADS, Tiny

_FIRST_FAILED: dict[str, str] = {}  # class -> name of the first failed step


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    """The tiny CPU kernels spend their time on thread hand-offs when torch uses every core of this
    machine: the 28-step fit of the sync arm took 167 s at the default 16 threads, 9.7 s at 4."""
    before = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    yield
    torch.set_num_threads(before)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "incremental: the steps of the class build on each other, in file order"
    )


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> None:
    failed = call.excinfo is not None and not call.excinfo.errisinstance(pytest.skip.Exception)
    if "incremental" in item.keywords and failed:
        _FIRST_FAILED.setdefault(str(item.cls), item.name)


def pytest_runtest_setup(item: pytest.Item) -> None:
    if "incremental" in item.keywords and str(item.cls) in _FIRST_FAILED:
        pytest.xfail(f"an earlier step failed: {_FIRST_FAILED[str(item.cls)]}")


@pytest.fixture
def tiny(project: Path, monkeypatch: pytest.MonkeyPatch) -> Tiny:
    """This process as a clean user of the tiny project (the module's ``project``): the fake
    encoders and the fake judge in place of the pinned models."""
    tiny_project.enter_project(monkeypatch, project)
    fakes.FakeEncoders(tiny_project.pool_captions()).install(monkeypatch)
    monkeypatch.setattr(VLMEngine, "for_audit", fakes.FakeJudge)
    return Tiny(project)


@pytest.fixture(scope="module")
def drawn() -> list[list[int]]:
    """The caption rows each call of the fake FLUX generator was asked for (all tests)."""
    return []


@pytest.fixture(scope="module")
def redrawn() -> list[list[int]]:
    """The caption rows each call of the fake SD1.4 generator was asked for."""
    return []


@pytest.fixture
def arms_fit_the_tiny_project(monkeypatch: pytest.MonkeyPatch) -> None:
    render_project.use_arms(monkeypatch, render_project.arms_that_fit())


@pytest.fixture
def render_fakes(
    tiny: Tiny,
    monkeypatch: pytest.MonkeyPatch,
    drawn: list[list[int]],
    redrawn: list[list[int]],
) -> None:
    """The renders of the render-arm tests: a fake generator that records what it draws, and fake
    encoders that put a render near the text of its caption."""
    pictures = {f"render-{row}.jpg": tiny_project.caption(row) for row in range(tiny_project.TRAIN)}
    pictures |= {
        f"redraw-{row}.jpg": tiny_project.caption(row) for row in range(tiny_project.TRAIN)
    }
    fakes.FakeEncoders({**tiny_project.pool_captions(), **pictures}).install(monkeypatch)

    def make_generate(ctx, renderer="flux4b"):
        settings, execution = render_generation(ctx.config, renderer)
        # the SD1.4 redraw draws other pixels of the same captions into other file names
        redraw = renderer == "sd14"
        fake = FakeGenerate(
            execution.effective_settings(settings),
            ctx.root,
            name=render_project.redraw_name if redraw else render_project.render_name,
            salt="/sd14" if redraw else "",
        )

        def generate(requests, directory):
            rows = sorted(int(request.key.split(":")[0]) for request in requests)
            (redrawn if redraw else drawn).append(rows)
            return fake(requests, directory)

        return generate

    monkeypatch.setattr(renders, "make_generate", make_generate)
