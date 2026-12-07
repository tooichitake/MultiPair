"""The file helpers: deflate NPZ, sharded JSONL records, page-cache drop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.utils.io import (
    ShardedRecordWriter,
    atomic_write,
    load_npz,
    read_records,
    save_npz,
    shard_paths,
    write_csv,
)


def rows() -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {"step": step, "loss": float(rng.random()), "caption": "ein Hund äh ☃", "ids": [1, 2]}
        for step in range(500)
    ]


def test_a_compressed_npz_loads_bit_exact_through_the_same_loader(tmp_path: Path) -> None:
    arrays = {
        "image_ids": np.asarray([f"image:{index:064x}" for index in range(300)]),
        "per_image_CIDEr": np.random.default_rng(1).random(300),
        "indices": np.arange(300, dtype=np.int32),
    }
    save_npz(tmp_path / "plain.npz", **arrays)
    save_npz(tmp_path / "packed.npz", compressed=True, **arrays)
    plain, packed = load_npz(tmp_path / "plain.npz"), load_npz(tmp_path / "packed.npz")
    assert list(plain) == list(packed) == list(arrays)
    for name, values in arrays.items():
        assert packed[name].dtype == values.dtype
        np.testing.assert_array_equal(packed[name], values)
        np.testing.assert_array_equal(plain[name], values)
    assert (tmp_path / "packed.npz").stat().st_size < 0.8 * (tmp_path / "plain.npz").stat().st_size


def test_record_shards_read_in_order_and_resume(tmp_path: Path) -> None:
    records = rows()
    with ShardedRecordWriter(tmp_path, rows_per_shard=200) as writer:
        writer.extend(records[:200])  # shard 0
    with ShardedRecordWriter(tmp_path, rows_per_shard=200) as writer:
        assert writer.committed_rows == 200  # counted from the committed shard
        writer.extend(records[200:])  # shards 1 and 2 (the last one on close)
    assert [path.name for path in shard_paths(tmp_path)] == [
        "part-000000.jsonl",
        "part-000001.jsonl",
        "part-000002.jsonl",
    ]
    assert list(read_records(tmp_path)) == records
    # the row index is dropped: a restart counts the rows of every shard
    (tmp_path / "part.rows.json").unlink()
    assert ShardedRecordWriter(tmp_path).committed_rows == 500
    (tmp_path / "part-000001.jsonl").unlink()  # a gap in the sequence stays an error
    with pytest.raises(ValueError, match="gap"):
        shard_paths(tmp_path)


def test_atomic_write_can_drop_the_page_cache_without_changing_the_bytes(tmp_path: Path) -> None:
    payload = json.dumps(rows()).encode()
    atomic_write(tmp_path / "x.bin", payload, drop_cache=True)
    assert (tmp_path / "x.bin").read_bytes() == payload


def test_atomic_write_leaves_only_the_target_file(tmp_path: Path) -> None:
    atomic_write(tmp_path / "a" / "b.txt", b"hello", durable=False)
    assert (tmp_path / "a" / "b.txt").read_text() == "hello"
    assert list((tmp_path / "a").iterdir()) == [tmp_path / "a" / "b.txt"]


def test_a_csv_has_one_column_per_key_in_order_of_appearance_and_floats_exactly(
    tmp_path: Path,
) -> None:
    path = write_csv(tmp_path / "rows.csv", [{"a": 1, "b": 0.1 + 0.2}, {"a": 2, "c": "x,y"}])
    assert path.read_bytes().decode() == 'a,b,c\r\n1,0.30000000000000004,\r\n2,,"x,y"\r\n'
    assert write_csv(tmp_path / "none.csv", []).read_bytes() == b"\r\n"
