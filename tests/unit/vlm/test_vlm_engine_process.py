"""VLMEngine against a real worker subprocess running the fake LLM (CPU only, a few seconds)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from caption_curation.audit.judges import judge_contract
from caption_curation.config import AuditConfig, EngineConfig
from caption_curation.vlm.engine import VLMEngine
from caption_curation.vlm.options import audit_options
from fakes.paths import TESTS


class RecordingWatchdog:
    def __init__(self) -> None:
        self.registered: list[int] = []
        self.unregistered: list[int] = []

    def register_process_group(self, pgid: int) -> None:
        self.registered.append(pgid)

    def unregister_process_group(self, pgid: int) -> None:
        self.unregistered.append(pgid)


@pytest.fixture
def engine_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTHONPATH", str(TESTS))
    (tmp_path / "model").mkdir()

    def build(watchdog=None, contract=None, max_busy_gpu_bytes=None, **runtime) -> VLMEngine:
        audit = AuditConfig()
        contract = contract or judge_contract(audit.judge_options)
        options = audit_options(audit, tmp_path / "model", contract)
        return VLMEngine(
            options,
            tmp_path / "work",
            root=tmp_path,
            runtime=replace(EngineConfig(), **runtime),
            watchdog=watchdog,
            judge_contract=contract,
            worker_module="fakes.vllm_worker",
            max_busy_gpu_bytes=max_busy_gpu_bytes,
        )

    return build


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _rows(*captions: str) -> list[dict]:
    return [
        {"key": f"q{index}", "caption": caption, "image_path": "a.jpg"}
        for index, caption in enumerate(captions)
    ]


def test_engine_round_trip_and_teardown(tmp_path: Path, engine_factory) -> None:
    Image.new("RGB", (32, 32), (9, 9, 9)).save(tmp_path / "a.jpg")
    watchdog = RecordingWatchdog()
    with engine_factory(batch_rows=2, watchdog=watchdog) as engine:
        assert engine.ready is None  # the worker starts with the first request
        rows = _rows(*["a dog"] * 5)
        answers = engine.judge(rows)
        assert engine.ready["state"] == "ready"
        assert engine.ready["runtime_environment"]["VLLM_BATCH_INVARIANT"] == "0"
        assert [row["key"] for row in answers] == [row["key"] for row in rows]
        assert all(row["raw"].startswith("echo ") for row in answers)
        assert len(engine.batches) == 3  # judge files of at most 2 rows
        session = engine.session_dir
        pgid = engine.worker_pid
    assert watchdog.registered == [pgid] and watchdog.unregistered == [pgid]
    assert not _group_alive(pgid)
    logged = (session / "batches.jsonl").read_text().splitlines()
    assert [json.loads(line)["rows"] for line in logged] == [2, 2, 1]
    assert not list(session.glob("*.jsonl.*")) and not list(session.glob("*.in.jsonl"))
    assert json.loads((session / "ready.json").read_text())["state"] == "ready"
    assert json.loads((session / "engine.json").read_text())["enable_prefix_caching"] is False


def test_engine_detects_a_crashed_worker(tmp_path: Path, engine_factory) -> None:
    Image.new("RGB", (32, 32)).save(tmp_path / "a.jpg")
    engine = engine_factory()
    engine.start()
    pgid = engine.worker_pid
    with pytest.raises(RuntimeError, match="exited"):
        engine.judge(_rows("CRASH"))
    assert engine.worker_pid is None
    assert not _group_alive(pgid)


def test_engine_timeout_kills_the_group(tmp_path: Path, engine_factory) -> None:
    Image.new("RGB", (32, 32)).save(tmp_path / "a.jpg")
    engine = engine_factory(request_timeout_seconds=1.0, hang_retries=0)
    engine.start()
    pgid = engine.worker_pid
    with pytest.raises(TimeoutError):
        engine.judge(_rows("SLEEP"))
    assert not _group_alive(pgid)


def test_a_stalled_worker_is_replaced_and_the_file_sent_again(
    tmp_path: Path, engine_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (32, 32)).save(tmp_path / "a.jpg")
    monkeypatch.setenv("FAKE_HANG_MARKER", str(tmp_path / "hung-once"))
    engine = engine_factory(min_stall_seconds=2.0, stall_seconds_per_row=0.1)
    with engine:
        engine.start()
        first = engine.worker_pid
        (answer,) = engine.judge(_rows("HANG_ONCE a dog"))
        assert answer["raw"].startswith("echo ")
        assert len(engine.restarts) == 1 and engine.restarts[0]["kind"] == "judge"
        assert engine.worker_pid != first
    assert not _group_alive(first)
    sessions = sorted(path.name for path in (tmp_path / "work").iterdir())
    assert len(sessions) == 2  # the stalled session directory is kept


def test_a_real_engine_refuses_a_busy_gpu(engine_factory, monkeypatch: pytest.MonkeyPatch) -> None:
    from caption_curation.vlm import engine as engine_module

    monkeypatch.setattr(engine_module, "gpu_memory_used_bytes", lambda: 9 * 1024**3)
    engine = engine_factory(max_busy_gpu_bytes=1024**3)
    with pytest.raises(RuntimeError, match=r"already holds 9\.0 GiB"):
        engine.start()
    assert engine.session_dir is None  # nothing was launched
