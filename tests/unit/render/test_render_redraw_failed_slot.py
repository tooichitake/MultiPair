"""A failed slot of the SD1.4 redraw is charged and reported; it does not block the chunk."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation.config import SD_14, Config
from caption_curation.render.bank import RenderBank
from caption_curation.render.draw import render_generation, runner_generate
from caption_curation.render.ensure import EnsureReport, RenderError, ensure_renders
from fakes.generation import FakePipeline, factory_for, plain_execution, use_seed_only_generators
from fakes.renders import FakeEncode, caption_lists

NUM_CAPTIONS = 12


def redraw(root: Path, pipe: FakePipeline) -> tuple[RenderBank, Callable[[], EnsureReport]]:
    """The bank and the call of ``ensure_renders`` over the real runner and a fake pipeline."""
    settings, _ = render_generation(Config(), SD_14)  # attempt policy "initial", one attempt
    settings = replace(settings, width=64, height=64, batch_size=2)
    execution = plain_execution()
    ids, texts = caption_lists(NUM_CAPTIONS)
    bank = RenderBank(root / "bank")
    generate = runner_generate(
        settings,
        execution,
        root=root,
        cache_dir=root / "cache",
        pipeline_factory=factory_for(pipe, root / "snapshot"),
    )

    def call() -> EnsureReport:
        return ensure_renders(
            bank,
            list(range(NUM_CAPTIONS)),
            ids,
            texts,
            settings=settings,
            execution=execution,
            generate=generate,
            encode=FakeEncode(root / "encode"),
            root=root,
            chunk_size=NUM_CAPTIONS,
        )

    return bank, call


def test_a_failed_batch_of_the_redraw_commits_the_rest_and_is_redrawn_next_time(
    tmp_path: Path, monkeypatch
) -> None:
    use_seed_only_generators(monkeypatch)
    bank, call = redraw(tmp_path, FakePipeline(failures={1: ValueError("a bad batch")}))
    with pytest.raises(RenderError, match=r"2 renders failed.*\[2, 3\]"):
        call()
    bank.refresh()
    assert len(bank) == NUM_CAPTIONS - 2

    pipe = FakePipeline()
    bank, call = redraw(tmp_path, pipe)
    report = call()
    bank.refresh()
    assert (report.drawn, report.failed, len(bank), len(pipe.calls)) == (2, (), NUM_CAPTIONS, 1)

    pipe = FakePipeline()
    bank, call = redraw(tmp_path, pipe)
    report = call()
    assert (report.drawn, report.failed, len(pipe.calls)) == (0, (), 0)
