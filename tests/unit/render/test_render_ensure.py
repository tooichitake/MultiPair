"""``ensure_renders``: only the rows the bank lacks are drawn, chunk by chunk, and a restart
repeats at most the chunk it was in (CPU: fake generator and encoder, plus the real runner over a
fake pipeline)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from caption_curation.config import Config
from caption_curation.render.bank import COLUMNS, RenderBank
from caption_curation.render.draw import render_generation, render_seed, runner_generate
from caption_curation.render.ensure import EnsureReport, RenderError, ensure_renders
from caption_curation.utils import env
from caption_curation.utils.integrity import IntegrityError
from fakes.generation import FakePipeline, factory_for, plain_execution, use_seed_only_generators
from fakes.renders import (
    FakeEncode,
    FakeGenerate,
    assert_features,
    caption_lists,
    make_base_part,
    snapshot,
)

IDS, TEXTS = caption_lists(30)
SETTINGS, EXECUTION = render_generation(Config())


def ensure(bank, rows, tmp_path, *, generate=None, encode=None, **options) -> EnsureReport:
    return ensure_renders(
        bank,
        rows,
        IDS,
        TEXTS,
        settings=SETTINGS,
        execution=EXECUTION,
        generate=generate or FakeGenerate(SETTINGS, tmp_path),
        encode=encode or FakeEncode(tmp_path / "encoded"),
        root=tmp_path,
        **options,
    )


def test_nothing_is_drawn_for_rows_the_bank_covers(tmp_path):
    make_base_part(tmp_path / "bank", range(10), IDS, TEXTS)
    before = snapshot(tmp_path / "bank")
    generate, encode = FakeGenerate(SETTINGS, tmp_path), FakeEncode(tmp_path / "encoded")
    report = ensure(
        RenderBank(tmp_path / "bank"), [3, 5, 3, 9], tmp_path, generate=generate, encode=encode
    )
    assert (report.requested, report.covered, report.drawn, report.failed) == (3, 3, 0, ())
    assert generate.calls == [] and encode.calls == []  # no model, no encoder
    assert snapshot(tmp_path / "bank") == before  # and the bank is not written
    empty = ensure(RenderBank(tmp_path / "bank"), [], tmp_path)
    assert (empty.requested, empty.drawn) == (0, 0)


def test_only_the_missing_rows_are_drawn_in_chunks_that_commit_with_their_features(tmp_path):
    make_base_part(tmp_path / "bank", [1, 2], IDS, TEXTS)
    bank = RenderBank(tmp_path / "bank")
    generate = FakeGenerate(SETTINGS, tmp_path)
    encode = FakeEncode(tmp_path / "encoded")
    report = ensure(
        bank, [7, 1, 5, 2, 3, 6, 4, 5], tmp_path, generate=generate, encode=encode, chunk_size=2
    )
    assert (report.requested, report.covered, report.drawn) == (7, 2, 5)
    # ascending rows, two per chunk; the covered rows 1 and 2 never reach the generator
    assert [[r.key for r in requests] for requests, _ in generate.calls] == [
        ["3:1", "4:1"],
        ["5:1", "6:1"],
        ["7:1"],
    ]
    assert [len(call[0]) for call in encode.calls] == [2, 2, 1]
    ledgers = sorted(p.name.split("-")[0] for p in (tmp_path / "bank/drawing").iterdir())
    assert ledgers == ["chunk_0000", "chunk_0001", "chunk_0002"]
    assert report.chunks == tuple(directory.name for _, directory in generate.calls)
    assert len(bank) == 7 and bank.caption_rows.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert bank.verify_pictures(sample=20) == 7
    bank.view([7, 1, 4], tmp_path / "arm")
    assert_features(tmp_path / "arm", [7, 1, 4])
    # the generator that wrote the pictures is recorded with the first chunk, with a dictionary
    generator = RenderBank(tmp_path / "bank")
    manifest = json.loads((tmp_path / "bank" / "manifest.json").read_text())["generator"]
    assert manifest["model_id"] == SETTINGS.model_id
    assert manifest["transformer"]["repo"] == "black-forest-labs/FLUX.2-klein-4b-fp8"
    meaning = json.loads((tmp_path / "bank" / "data_dictionary.json").read_text())
    assert set(COLUMNS) <= set(meaning["chunks/chunk_NNNN/renders.npz"])
    assert generator.column("seed").tolist()[-1] == render_seed(SETTINGS, IDS[7], TEXTS[7])
    # asking again draws nothing
    again = ensure(bank, [1, 2, 3, 4, 5, 6, 7], tmp_path, generate=generate, encode=encode)
    assert again.drawn == 0 and len(generate.calls) == 3


def test_a_stale_bank_object_does_not_draw_what_another_object_already_added(tmp_path):
    stale, current = RenderBank(tmp_path / "bank"), RenderBank(tmp_path / "bank")
    assert len(stale) == 0  # reads (and caches) the empty bank
    ensure(current, [1, 2, 3], tmp_path)
    generate = FakeGenerate(SETTINGS, tmp_path)
    report = ensure(stale, [2, 3, 4], tmp_path, generate=generate)
    assert (report.covered, report.drawn) == (2, 1)
    assert [[r.key for r in requests] for requests, _ in generate.calls] == [["4:1"]]
    assert RenderBank(tmp_path / "bank").caption_rows.tolist() == [1, 2, 3, 4]


def test_the_request_of_a_caption_does_not_depend_on_what_is_drawn_with_it(tmp_path):
    first, second = FakeGenerate(SETTINGS, tmp_path / "a"), FakeGenerate(SETTINGS, tmp_path / "b")
    ensure(RenderBank(tmp_path / "a/bank"), [5], tmp_path / "a", generate=first)
    ensure(RenderBank(tmp_path / "b/bank"), [9, 3, 5, 12], tmp_path / "b", generate=second)
    [alone] = [r for requests, _ in first.calls for r in requests if r.key == "5:1"]
    [grouped] = [r for requests, _ in second.calls for r in requests if r.key == "5:1"]
    assert alone == grouped  # key, caption id, prompt, attempt, reference
    bank_a, bank_b = RenderBank(tmp_path / "a/bank"), RenderBank(tmp_path / "b/bank")
    seed_a = bank_a.column("seed")[bank_a.rows_of([5])[0]]
    seed_b = bank_b.column("seed")[bank_b.rows_of([5])[0]]
    assert seed_a == seed_b == render_seed(SETTINGS, IDS[5], TEXTS[5])
    assert bank_a.image_path(5).read_bytes() == bank_b.image_path(5).read_bytes()


def test_a_killed_run_resumes_with_the_chunk_it_was_in(tmp_path):
    # the ledgers an uninterrupted run uses
    clean = FakeGenerate(SETTINGS, tmp_path / "clean")
    ensure(
        RenderBank(tmp_path / "clean/bank"),
        range(6),
        tmp_path / "clean",
        generate=clean,
        chunk_size=2,
    )
    # the same run, killed in its second chunk
    killed = FakeGenerate(SETTINGS, tmp_path, interrupt_on_call=1)
    bank = RenderBank(tmp_path / "bank")
    with pytest.raises(KeyboardInterrupt):
        ensure(bank, range(6), tmp_path, generate=killed, chunk_size=2)
    assert bank.caption_rows.tolist() == [0, 1]  # the first chunk is committed, the second is not
    resumed = FakeGenerate(SETTINGS, tmp_path)
    report = ensure(
        RenderBank(tmp_path / "bank"), range(6), tmp_path, generate=resumed, chunk_size=2
    )
    assert report.drawn == 4 and resumed.requested_keys == ["2:1", "3:1", "4:1", "5:1"]
    # same chunk number and same digest as the clean run: the generation ledger is found again
    assert [d.name for _, d in resumed.calls] == [d.name for _, d in clean.calls[1:]]
    assert RenderBank(tmp_path / "bank").caption_rows.tolist() == [0, 1, 2, 3, 4, 5]


def test_a_failed_slot_is_reported_and_the_other_pictures_are_committed(tmp_path):
    generate = FakeGenerate(SETTINGS, tmp_path, failing=["4:1"])
    bank = RenderBank(tmp_path / "bank")
    with pytest.raises(RenderError, match="1 renders failed") as error:
        ensure(bank, [3, 4, 5], tmp_path, generate=generate, chunk_size=10)
    assert error.value.rows == (4,)
    assert bank.caption_rows.tolist() == [3, 5]
    retry = FakeGenerate(SETTINGS, tmp_path)
    report = ensure(bank, [3, 4, 5], tmp_path, generate=retry)  # drawn anew, in a fresh ledger
    assert report.drawn == 1 and retry.requested_keys == ["4:1"]
    assert bank.covered([3, 4, 5]).all()


def test_a_bank_drawn_for_other_captions_is_refused(tmp_path):
    make_base_part(tmp_path / "bank", [1, 2], IDS, TEXTS)
    other_ids = [f"other:{i}" for i in range(30)]
    generate = FakeGenerate(SETTINGS, tmp_path)
    with pytest.raises(IntegrityError, match="other captions"):
        ensure_renders(
            RenderBank(tmp_path / "bank"),
            [1, 5],
            other_ids,
            TEXTS,
            settings=SETTINGS,
            execution=EXECUTION,
            generate=generate,
            encode=FakeEncode(tmp_path / "encoded"),
            root=tmp_path,
        )
    assert generate.calls == []


def test_a_slot_drawn_under_another_seed_never_reaches_the_bank(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    with pytest.raises(IntegrityError, match="another seed"):
        ensure(bank, [1], tmp_path, generate=FakeGenerate(SETTINGS, tmp_path, wrong_seed=True))
    assert len(bank) == 0 and not (tmp_path / "bank" / "chunks").exists()


def test_the_disk_reserve_is_checked_before_a_chunk_is_drawn(tmp_path):
    generate = FakeGenerate(SETTINGS, tmp_path)
    with pytest.raises(OSError, match="Disk reserve"):
        ensure(
            RenderBank(tmp_path / "bank"),
            [1],
            tmp_path,
            generate=generate,
            min_free_bytes=10**18,
            backing_mount="",
        )
    assert generate.calls == []


def test_rows_outside_the_captions_and_a_bad_chunk_size_are_refused(tmp_path):
    with pytest.raises(ValueError, match="must lie"):
        ensure(RenderBank(tmp_path / "bank"), [30], tmp_path)
    with pytest.raises(ValueError, match="must lie"):
        ensure(RenderBank(tmp_path / "bank"), [-1], tmp_path)
    with pytest.raises(ValueError, match="chunk_size"):
        ensure(RenderBank(tmp_path / "bank"), [1], tmp_path, chunk_size=0)


def test_the_real_runner_over_a_fake_pipeline_draws_the_seeded_pictures_once(tmp_path, monkeypatch):
    use_seed_only_generators(monkeypatch)
    settings = replace(SETTINGS, width=64, height=64, batch_size=2)
    pipe = FakePipeline()
    factory = factory_for(pipe, tmp_path / "snapshot")
    generate = runner_generate(
        settings,
        plain_execution(),
        root=tmp_path,
        cache_dir=tmp_path / "cache",
        pipeline_factory=factory,
    )
    bank = RenderBank(tmp_path / "bank")

    def run(rows):
        return ensure_renders(
            bank,
            rows,
            IDS,
            TEXTS,
            settings=settings,
            execution=plain_execution(),
            generate=generate,
            encode=FakeEncode(tmp_path / "encoded"),
            root=tmp_path,
            chunk_size=3,
        )

    report = run([4, 8, 2, 6])
    assert report.drawn == 4 and len(factory.loads) == 2  # one pipeline load per chunk
    drawn_seeds = sorted(seed for call in pipe.calls for seed in call["seeds"])
    assert drawn_seeds == sorted(render_seed(settings, IDS[r], TEXTS[r]) for r in (2, 4, 6, 8))
    assert {p for call in pipe.calls for p in call["prompt"]} == {TEXTS[r] for r in (2, 4, 6, 8)}
    assert (bank.column("width") == 64).all() and bank.verify_pictures(sample=4) == 4
    assert run([2, 4, 6, 8]).drawn == 0 and len(factory.loads) == 2  # nothing is loaded again


def test_the_report_says_which_gpu_drew_the_renders_and_how_fast(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(
        env, "device_name", lambda device: asked.append(device) or "Test GPU"
    )  # the machine's GPU name
    make_base_part(tmp_path / "bank", [1, 2], IDS, TEXTS)
    bank = RenderBank(tmp_path / "bank")
    report = ensure(bank, [1, 2, 3, 4, 5], tmp_path)
    assert report.drawn == 3 and report.device == "Test GPU" and asked == [SETTINGS.device]
    assert report.images_per_second == pytest.approx(3 / report.seconds)
    # a bank that holds every row draws nothing: no device, no rate (the render cost is not
    # this call's)
    again = ensure(bank, [1, 2, 3], tmp_path)
    assert again.drawn == 0 and again.device == "none" and again.images_per_second is None
    assert asked == [SETTINGS.device]  # the device was not even asked
