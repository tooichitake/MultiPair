"""The watchdog's peak record and stop, the cgroup split, and the page releases behind reads."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import AuditConfig
from caption_curation.data.feature_store import RowArray
from caption_curation.training.pcmnet_loss_weights import pair_dot
from caption_curation.utils import memory
from caption_curation.utils.memory import MemoryWatchdog
from caption_curation.vlm import worker
from caption_curation.vlm.options import audit_options


def fake_cgroup(root: Path, *, current: int, anon: int, file: int, maximum: str) -> None:
    group = root / "job"
    group.mkdir(parents=True, exist_ok=True)
    (group / "memory.current").write_text(f"{current}\n")
    (group / "memory.max").write_text(f"{maximum}\n")
    (group / "memory.stat").write_text(f"anon {anon}\nfile {file}\nshmem 0\nkernel 1000\nslab 5\n")


@pytest.fixture
def cgroup_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(memory, "CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(memory, "current_cgroup", lambda: "/job")
    return tmp_path


def test_the_cgroup_split_separates_anonymous_memory_from_page_cache(cgroup_root: Path) -> None:
    gib = 1024**3
    fake_cgroup(cgroup_root, current=15 * gib, anon=4 * gib, file=11 * gib, maximum=str(16 * gib))
    split = memory.cgroup_memory_split()
    assert split["anon"] == 4 * gib and split["file"] == 11 * gib and split["current"] == 15 * gib


def test_the_watchdog_records_the_largest_processes_and_the_cgroup_at_its_peak(
    cgroup_root: Path,
) -> None:
    fake_cgroup(cgroup_root, current=5, anon=3, file=2, maximum="max")
    with MemoryWatchdog(interval=60.0) as watchdog:
        pass
    assert watchdog.peak_pss_bytes > 0
    top = watchdog.peak_processes[0]
    assert top["pss_bytes"] > 0 and top["name"] and isinstance(top["pid"], int)
    assert watchdog.peak_cgroup["anon"] == 3


def test_the_watchdog_stops_the_job_when_the_host_runs_out_of_memory(
    cgroup_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cgroup(cgroup_root, current=5, anon=3, file=2, maximum="max")
    interrupted = []
    monkeypatch.setattr(memory._thread, "interrupt_main", lambda: interrupted.append(True))
    monkeypatch.setattr(memory, "host_available_bytes", lambda: 1000)
    with MemoryWatchdog(interval=0.01, min_available_bytes=2000) as watchdog:
        for _ in range(200):
            if watchdog.triggered:
                break
            time.sleep(0.01)
    assert interrupted and watchdog.triggered["reason"] == "host_available"
    assert watchdog.triggered["host_available_bytes"] == 1000
    assert watchdog.triggered["processes"]


# --------------------------------------------------------------------------------------------------
# Page releases behind bank reads
# --------------------------------------------------------------------------------------------------


def stored_bank(path: Path, rows: int = 300, width: int = 8) -> tuple[RowArray, np.ndarray]:
    values = np.random.default_rng(0).standard_normal((rows, width)).astype(np.float32)
    np.save(path, values)
    return RowArray.of(np.load(path, mmap_mode="r")), values


def test_pair_dot_does_not_depend_on_the_chunk_and_leaves_the_rows_readable(tmp_path: Path) -> None:
    left, values = stored_bank(tmp_path / "l.npy")
    right, other = stored_bank(tmp_path / "r.npy")
    rows = np.random.default_rng(1).integers(0, 300, 1000)
    columns = np.random.default_rng(2).integers(0, 300, 1000)
    big = pair_dot(left, rows, right, columns, chunk=1000)
    small = pair_dot(left, rows, right, columns, chunk=7, drop_cache=True)
    np.testing.assert_array_equal(big, small)  # bit for bit
    np.testing.assert_allclose(big, np.einsum("ij,ij->i", values[rows], other[columns]), rtol=1e-5)
    np.testing.assert_array_equal(left.take(rows[:5]), values[rows[:5]])  # still readable


def test_release_with_drop_cache_keeps_the_values(tmp_path: Path) -> None:
    bank, values = stored_bank(tmp_path / "b.npy")
    first = bank.take(np.arange(0, 300, 3))
    bank.release(drop_cache=True)
    np.testing.assert_array_equal(bank.take(np.arange(0, 300, 3)), first)
    np.testing.assert_array_equal(first, values[::3])


# --------------------------------------------------------------------------------------------------
# The multimodal processor cache of the audit engine
# --------------------------------------------------------------------------------------------------


def test_the_audit_engine_passes_the_processor_cache_size_on() -> None:
    from caption_curation.audit.judges import judge_contract

    config = AuditConfig()
    contract = judge_contract(config.judge_options)
    default = audit_options(config, "m", contract)
    assert default.mm_processor_cache_gb is None
    assert "mm_processor_cache_gb" not in worker.engine_kwargs(default.to_json())  # vLLM's 4 GiB
    off = audit_options(
        replace(config, engine=replace(config.engine, mm_processor_cache_gb=0.0)), "m", contract
    )
    assert worker.engine_kwargs(off.to_json())["mm_processor_cache_gb"] == 0.0
    with pytest.raises(ValueError, match="mm_processor_cache_gb"):
        replace(default, mm_processor_cache_gb=-1.0)
