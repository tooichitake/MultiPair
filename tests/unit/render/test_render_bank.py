"""The render bank: coverage, append-only chunks with ``ids.json`` last, views with row maps."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from caption_curation.render.bank import ARRAYS, COLUMNS, RenderBank, picture_name
from caption_curation.utils.integrity import IntegrityError, WarningLog
from fakes.renders import (
    assert_features,
    caption_lists,
    fake_chunk,
    make_base_part,
    sha_of,
    snapshot,
)

IDS, TEXTS = caption_lists(40)


def append(bank: RenderBank, tmp_path: Path, rows: list[int], tag: str) -> None:
    columns, files, pictures = fake_chunk(tmp_path, rows, IDS, TEXTS, tag)
    bank.append(columns, files, pictures)


def test_two_arms_share_one_stored_copy_and_a_later_append_does_not_change_an_earlier_view(
    tmp_path,
):
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [5, 2, 9], "a")
    bank.view([2, 9, 5], tmp_path / "arm_a")
    assert bank.missing([9, 7, 7, 1]).tolist() == [7, 1]
    append(bank, tmp_path, [7, 1], "b")
    bank.view([1, 5, 5, 9], tmp_path / "arm_b")  # shares 5 and 9 with the first arm, draws 5 twice
    assert len(bank) == 5
    assert_features(tmp_path / "arm_a", [2, 9, 5])
    assert_features(tmp_path / "arm_b", [1, 5, 5, 9])
    # the chunk files are hard links of the encoder output and of every view: stored once
    chunk = tmp_path / "bank" / "chunks" / "chunk_0000" / "clip_patches.npy"
    assert os.stat(chunk).st_nlink >= 3
    # the bank survives a restart and refuses to hold a render twice
    again = RenderBank(tmp_path / "bank")
    assert again.missing([5, 30]).tolist() == [30]
    with pytest.raises(ValueError, match="once"):
        append(again, tmp_path, [5], "c")
    empty = tmp_path / "arm_empty"
    again.view([], empty)
    assert (empty / "index.json").is_file()


def test_an_interrupted_append_leaves_the_bank_consistent_and_is_replaced(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [0, 1], "a")
    broken = tmp_path / "bank" / "chunks" / "chunk_0001"  # an append that died before ids.json
    broken.mkdir()
    for name in ARRAYS:
        np.save(broken / f"{name}.npy", np.zeros((2, 3, 2), np.float32))
    after_crash = RenderBank(tmp_path / "bank")
    assert len(after_crash) == 2 and after_crash.missing([0, 2, 3]).tolist() == [2, 3]
    after_crash.view([1, 0], tmp_path / "arm")  # a reader never sees the broken chunk
    assert_features(tmp_path / "arm", [1, 0])
    append(after_crash, tmp_path, [2, 3], "b")  # replaces the remains
    again = RenderBank(tmp_path / "bank")
    assert len(again) == 4 and [p.name for p in again.chunks()] == ["chunk_0000", "chunk_0001"]
    again.view([3, 0, 2], tmp_path / "arm2")
    assert_features(tmp_path / "arm2", [3, 0, 2])
    columns, files, pictures = fake_chunk(tmp_path, [4], IDS, TEXTS, "c")
    columns["caption_row"] = np.asarray([4, 5])  # the table and the arrays disagree
    with pytest.raises(ValueError, match=r"rows|missing"):
        again.append(columns, files, pictures)


def test_pictures_a_dead_append_linked_are_reused_and_a_different_one_is_refused(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    columns, files, pictures = fake_chunk(tmp_path, [3, 4], IDS, TEXTS, "a")
    # the append dies right after linking its pictures: they exist, no chunk lists them
    for row, source in zip([3, 4], pictures, strict=True):
        target = bank.image_path(row)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)
    assert len(bank) == 0 and bank.missing([3, 4]).tolist() == [3, 4]
    bank.append(columns, files, pictures)  # the same pictures: accepted
    assert os.stat(bank.image_path(3)).st_nlink >= 2
    assert bank.image_path(3).relative_to(bank.directory).as_posix() == picture_name(3)
    other = RenderBank(tmp_path / "other")
    other.image_path(7).parent.mkdir(parents=True, exist_ok=True)
    other.image_path(7).write_bytes(b"not the picture")
    columns, files, pictures = fake_chunk(tmp_path, [7], IDS, TEXTS, "b")
    with pytest.raises(IntegrityError, match="another picture"):
        other.append(columns, files, pictures)


def test_a_stale_instance_never_removes_a_chunk_another_instance_committed(tmp_path):
    first, stale = RenderBank(tmp_path / "bank"), RenderBank(tmp_path / "bank")
    append(first, tmp_path, [0, 1], "a")
    assert len(stale) == 2  # reads the disk now
    append(first, tmp_path, [2], "b")
    append(stale, tmp_path, [3], "c")  # re-reads the disk: becomes chunk_0002
    fresh = RenderBank(tmp_path / "bank")
    assert fresh.rows_of([0, 1, 2, 3]).tolist() == [0, 1, 2, 3]
    assert fresh.rows_of([3, 9]).tolist() == [3, -1]


def test_a_chunk_of_another_dtype_or_row_shape_is_refused(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [0], "a")
    columns, files, pictures = fake_chunk(tmp_path, [1], IDS, TEXTS, "b")
    np.save(files["clip_global"], np.zeros((1, 2), np.float32))
    with pytest.raises(ValueError, match="float16"):
        bank.append(columns, files, pictures)
    columns, files, pictures = fake_chunk(tmp_path, [1], IDS, TEXTS, "c")
    np.save(files["siglip_image"], np.zeros((1, 9), np.float32))
    with pytest.raises(ValueError, match="row shape"):
        bank.append(columns, files, pictures)
    columns, files, pictures = fake_chunk(tmp_path, [1], IDS, TEXTS, "d")
    del columns["sha256"]
    with pytest.raises(ValueError, match="sha256"):
        bank.append(columns, files, pictures)
    assert len(bank) == 1  # nothing of the refused appends is left in the bank


def test_coverage_lookups_run_over_a_base_part_and_the_chunks(tmp_path):
    make_base_part(tmp_path / "bank", [3, 1, 20, 8], IDS, TEXTS)
    bank = RenderBank(tmp_path / "bank")
    assert bank.has_base and len(bank) == 4 and bank.caption_rows.tolist() == [1, 3, 8, 20]
    assert bank.rows_of([20, 1, 4]).tolist() == [3, 0, -1]
    assert bank.covered([8, 9]).tolist() == [True, False]
    assert bank.missing([9, 3, 9, 30, 4]).tolist() == [9, 30, 4]  # distinct, first appearance
    append(bank, tmp_path, [30, 4], "a")  # chunk rows follow the base rows in caption-row order
    assert bank.caption_rows.tolist() == [1, 3, 8, 20, 30, 4]
    assert bank.rows_of([4, 30]).tolist() == [5, 4]
    assert bank.missing([9, 3, 9, 30, 4]).tolist() == [9]
    assert bank.column("sha256").tolist() == [sha_of(r) for r in (1, 3, 8, 20, 30, 4)]
    assert bank.column("seed")[-2:].tolist() == [1030, 1004]
    assert bank.caption_ids([4, 1]).tolist() == [IDS[4], IDS[1]]
    with pytest.raises(KeyError):
        bank.column("source")  # a base-only column is not in the chunks
    for name in COLUMNS:
        assert len(bank.column(name)) == 6


def test_a_view_reads_base_and_chunk_rows_in_the_arms_order(tmp_path):
    make_base_part(tmp_path / "bank", [3, 1, 20, 8], IDS, TEXTS)
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [30, 4], "a")
    rows = [30, 3, 20, 20, 4, 1]
    bank.view(rows, tmp_path / "arm")
    assert_features(tmp_path / "arm", rows)
    base_only = [8, 1]
    bank.view(base_only, tmp_path / "arm_base")  # rebuilt: nothing of the first view mixes in
    assert_features(tmp_path / "arm_base", base_only)
    bank.view(rows, tmp_path / "arm")  # the stage started again
    assert_features(tmp_path / "arm", rows)
    with pytest.raises(KeyError, match="no render"):
        bank.view([3, 99], tmp_path / "arm_missing")


def test_reading_a_bank_never_writes_into_it(tmp_path):
    sha256 = make_base_part(tmp_path / "bank", [0, 5, 6], IDS, TEXTS)
    before = snapshot(tmp_path / "bank")
    bank = RenderBank(tmp_path / "bank", identity={"clip": ["a", "1"]})
    assert bank.covered([5]).all() and bank.missing([5, 9]).tolist() == [9]
    bank.column("sha256")
    bank.check()
    assert bank.verify_pictures(sample=10) == 3
    bank.view([6, 0], tmp_path / "arm")
    assert_features(tmp_path / "arm", [6, 0])
    assert snapshot(tmp_path / "bank") == before  # no encoders.json, no chunks, no mtime change
    assert sha256 == [sha_of(r) for r in (0, 5, 6)]


def test_a_short_array_or_a_wrong_picture_is_found_before_it_shifts_rows(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [0, 1, 2], "a")
    assert bank.verify_pictures(sample=3) == 3
    np.save(
        tmp_path / "bank" / "chunks" / "chunk_0000" / "siglip_image.npy",
        np.zeros((2, 4), np.float32),
    )
    with pytest.raises(IntegrityError, match="2 rows"):
        bank.view([0], tmp_path / "arm")
    bank.image_path(1).unlink()
    bank.image_path(1).write_bytes(b"x")
    with pytest.raises(IntegrityError, match="differs from the hash"):
        bank.verify_pictures(sample=3)


def test_a_gap_between_chunks_or_a_row_in_two_parts_is_an_error(tmp_path):
    bank = RenderBank(tmp_path / "bank")
    append(bank, tmp_path, [0], "a")
    chunk = tmp_path / "bank" / "chunks"
    (chunk / "chunk_0001").mkdir()
    (chunk / "chunk_0001" / "ids.json").write_text(json.dumps({"caption_rows": [1]}))
    (chunk / "chunk_0003").mkdir()
    (chunk / "chunk_0003" / "ids.json").write_text(json.dumps({"caption_rows": [2]}))
    with pytest.raises(ValueError, match="gap"):
        len(RenderBank(tmp_path / "bank"))
    (chunk / "chunk_0003" / "ids.json").unlink()
    (chunk / "chunk_0003").rmdir()
    (chunk / "chunk_0001" / "ids.json").write_text(json.dumps({"caption_rows": [0]}))
    with pytest.raises(ValueError, match="twice"):
        len(RenderBank(tmp_path / "bank"))


def test_the_encoder_identity_is_written_once_and_a_bank_of_other_encoders_only_warns(tmp_path):
    WarningLog.bind(tmp_path / "warnings.jsonl")
    try:
        bank = RenderBank(tmp_path / "bank", identity={"clip": ["a", "1"], "siglip": ["b", "2"]})
        append(bank, tmp_path, [0], "a")
        assert json.loads((tmp_path / "bank" / "encoders.json").read_text())["clip"] == ["a", "1"]
        other = RenderBank(tmp_path / "bank", identity={"clip": ["a", "9"], "siglip": ["b", "2"]})
        other.view([0], tmp_path / "arm")  # warns, never raises
        assert_features(tmp_path / "arm", [0])
    finally:
        WarningLog.bind(None)
    kinds = [
        json.loads(line)["kind"] for line in (tmp_path / "warnings.jsonl").read_text().splitlines()
    ]
    assert kinds == ["render_bank_encoders"]


def test_the_generator_is_recorded_once_and_another_model_only_warns(tmp_path):
    WarningLog.bind(tmp_path / "warnings.jsonl")
    try:
        bank = RenderBank(tmp_path / "bank")
        bank.record_generator({"model_id": "m", "revision": "r1"})
        bank.record_generator({"model_id": "m", "revision": "r1"})
        assert not (tmp_path / "warnings.jsonl").exists()
        bank.record_generator({"model_id": "m", "revision": "r2"})
    finally:
        WarningLog.bind(None)
    [record] = [json.loads(x) for x in (tmp_path / "warnings.jsonl").read_text().splitlines()]
    assert record["kind"] == "render_bank_generator" and "revision" in record["message"]
    assert (
        json.loads((tmp_path / "bank" / "manifest.json").read_text())["generator"]["revision"]
        == "r1"
    )
