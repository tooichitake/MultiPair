"""Sharded records: the row index that spares a restart from counting every shard."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.utils import io as record_io
from caption_curation.utils.event_log import io_delta, operation, process_io
from caption_curation.utils.io import ShardedRecordWriter, read_records, write_json


def _write(directory: Path, rows: int, per_shard: int = 2) -> None:
    with ShardedRecordWriter(directory, rows_per_shard=per_shard) as writer:
        writer.extend([{"row": index} for index in range(rows)])


def test_a_restart_reads_the_row_index_instead_of_the_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, 5)
    assert (tmp_path / "part.rows.json").is_file()

    def refuse(path: Path) -> int:
        raise AssertionError(f"{path} was counted although the index is current")

    monkeypatch.setattr(record_io, "_count_lines", refuse)
    assert ShardedRecordWriter(tmp_path, rows_per_shard=2).committed_rows == 5


def test_a_stale_or_missing_index_falls_back_to_counting(tmp_path: Path) -> None:
    _write(tmp_path / "stale", 5)
    write_json(tmp_path / "stale" / "part.rows.json", {"shards": 1, "rows": 2})  # behind a crash
    assert ShardedRecordWriter(tmp_path / "stale").committed_rows == 5
    _write(tmp_path / "old", 3)
    (tmp_path / "old" / "part.rows.json").unlink()  # a directory written before the index
    resumed = ShardedRecordWriter(tmp_path / "old", rows_per_shard=2)
    assert resumed.committed_rows == 3
    resumed.extend([{"row": 3}, {"row": 4}])
    resumed.close()
    assert [row["row"] for row in read_records(tmp_path / "old")] == list(range(5))
    assert ShardedRecordWriter(tmp_path / "old").committed_rows == 5


def test_operations_record_the_bytes_written(tmp_path: Path) -> None:
    before = process_io()
    (tmp_path / "blob").write_bytes(b"x" * 100_000)
    delta = io_delta(before, process_io())
    if not delta:
        pytest.skip("no /proc/self/io on this system")
    if "disk_scope" in delta:  # system-wide disk counters (WSL): only their presence is certain
        assert delta["write_bytes"] >= 0
        return
    assert delta["wchar"] >= 100_000
    from caption_curation.utils.event_log import EventLog

    with EventLog(tmp_path / "events.jsonl") as events, operation("write", events, device=None):
        (tmp_path / "blob2").write_bytes(b"y" * 10_000)
    (record,) = list(record_io.read_jsonl(tmp_path / "events.jsonl"))
    assert record["io"]["wchar"] >= 10_000


def test_sharded_records_resume_after_their_last_commit(tmp_path: Path) -> None:
    writer = ShardedRecordWriter(tmp_path, rows_per_shard=3)
    writer.extend([{"row": index} for index in range(7)])
    assert writer.committed_rows == 6  # a crash loses only row 6
    resumed = ShardedRecordWriter(tmp_path, rows_per_shard=3)
    assert resumed.committed_rows == 6
    resumed.extend([{"row": index} for index in range(6, 9)])
    resumed.close()
    assert [row["row"] for row in read_records(tmp_path)] == list(range(9))
