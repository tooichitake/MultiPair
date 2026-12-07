"""Engine options, environment, command and output checks, built without launching anything."""

from __future__ import annotations

import json
import math
from dataclasses import fields, replace
from pathlib import Path

import pytest

from caption_curation.audit.judges import judge_contract
from caption_curation.config import AuditConfig, EngineConfig
from caption_curation.vlm import worker
from caption_curation.vlm.engine import VLMEngine, validate_rows
from caption_curation.vlm.options import (
    EngineOptions,
    audit_options,
    default_cudagraph_sizes,
    expected_runtime_flags,
    model_snapshot,
)
from caption_curation.vlm.process import (
    SOURCE_DIRECTORY,
    read_output,
    worker_command,
    worker_environment,
)


def judge_options(config: AuditConfig, model: str = "m") -> EngineOptions:
    contract = judge_contract(config.judge_options)
    return audit_options(config, model, contract)


def options(**changes) -> EngineOptions:
    """The audit engine options with ``changes`` applied (validated again)."""
    base = judge_options(AuditConfig())
    if "max_num_seqs" in changes and "cudagraph_sizes" not in changes:
        changes["cudagraph_sizes"] = ()
    return replace(base, **changes)


def test_default_cudagraph_sizes_cover_every_batch() -> None:
    assert default_cudagraph_sizes(64) == (1, 2, 4, 8, 16, 32, 48, 64)
    assert default_cudagraph_sizes(128)[-1] == 128
    assert default_cudagraph_sizes(5) == (1, 2, 4, 5)
    assert options(max_num_seqs=64).cudagraph_sizes[-1] == 64


@pytest.mark.parametrize(
    "overrides",
    [
        {"cudagraph_sizes": (1, 2, 4)},
        {"cudagraph_sizes": (4, 2, 64)},
        {"gpu_memory_utilization": 1.0},
        {"max_num_batched_tokens": -1},
        {"autotune_skip_ops": ("a,b",)},
        {"image_pixels": (10, 5)},
    ],
)
def test_engine_options_reject_invalid_values(overrides: dict) -> None:
    with pytest.raises(ValueError):
        options(**overrides)


def test_audit_options_follow_the_engine_table() -> None:
    built = judge_options(AuditConfig(), "/models/qjudger")
    assert (built.linear_backend, built.kv_cache_dtype) == ("b12x", "fp8")
    assert built.cudagraph_sizes == default_cudagraph_sizes(128)
    engine = replace(AuditConfig().engine, max_num_seqs=64, gpu_memory_utilization=0.85)
    custom = judge_options(AuditConfig(engine=engine))
    assert (custom.max_num_seqs, custom.gpu_memory_utilization) == (64, 0.85)


def test_audit_options_keep_the_judge_settings() -> None:
    config = AuditConfig()
    contract = judge_contract(config.judge_options)
    built = audit_options(config, "/models/qjudger", contract)
    assert (built.max_num_seqs, built.gpu_memory_utilization, built.max_model_len) == (
        128,
        0.88,
        12288,
    )
    assert config.engine.batch_rows == 1500
    assert dict(built.limit_mm_per_prompt) == {"image": 1}
    assert built.image_pixels is None and built.mm_processor_cache_gb is None
    assert built.enable_prefix_caching is False
    too_long = judge_contract({"max_new_tokens": 11000})
    with pytest.raises(ValueError):
        audit_options(config, "m", too_long)


def test_model_snapshot_path(tmp_path: Path) -> None:
    snapshot = tmp_path / "models/huggingface/models--org--name/snapshots/abc"
    snapshot.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        model_snapshot(tmp_path, "org/name", "abc")
    (snapshot / "config.json").write_text("{}")
    assert model_snapshot(tmp_path, "org/name", "abc") == snapshot


def _fake_environment(tmp_path: Path) -> Path:
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.write_text("")
    (prefix / "bin" / "x86_64-conda-linux-gnu-cc").write_text("")
    return python


def test_worker_environment(tmp_path: Path) -> None:
    python = _fake_environment(tmp_path)
    base = {"PATH": "/usr/bin", "CAPTION_CURATION_ROOT": "/x", "PYTHONPATH": "/extra", "HOME": "/h"}
    env = worker_environment(python, options(), base)
    prefix = str(tmp_path / "env")
    assert env["CUDA_HOME"] == prefix
    assert env["PATH"].startswith(f"{prefix}/bin")
    assert env["LIBRARY_PATH"].split(":")[0] == "/usr/lib/wsl/lib"
    assert env["TORCH_CUDA_ARCH_LIST"] == "12.0"
    assert env["FLASHINFER_CUDA_ARCH_LIST"] == "12.0a"
    assert env["MAX_JOBS"] == env["FLASHINFER_NINJA_JOBS"] == "2"
    assert env["NINJAFLAGS"] == "-j2"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    assert env["VLLM_BATCH_INVARIANT"] == "0"
    assert env["VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"] == "fp4_gemm"
    assert env["CC"].endswith("x86_64-conda-linux-gnu-cc")
    assert "CXX" not in env  # only compilers that exist
    assert "CAPTION_CURATION_ROOT" not in env
    assert env["PYTHONPATH"].split(":") == [str(SOURCE_DIRECTORY), "/extra"]
    assert env["HOME"] == "/h"
    off = options(v1_multiprocessing=False, autotune_skip_ops=())
    assert expected_runtime_flags(off) == {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_BATCH_INVARIANT": "0",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "",
    }


def test_worker_command(tmp_path: Path) -> None:
    command = worker_command(Path("/env/bin/python"), tmp_path, tmp_path / "engine.json", 7)
    assert command == [
        "/env/bin/python",
        "-m",
        "caption_curation.vlm.worker",
        "--root",
        str(tmp_path),
        "--engine-config",
        str(tmp_path / "engine.json"),
        "--response-fd",
        "7",
    ]


def test_engine_kwargs_from_options() -> None:
    built = judge_options(AuditConfig(), "/models/qjudger")
    kwargs = worker.engine_kwargs(json.loads(json.dumps(built.to_json())))
    assert kwargs == {
        "model": "/models/qjudger",
        "dtype": "bfloat16",
        "max_model_len": 12288,
        "gpu_memory_utilization": 0.88,
        "max_num_seqs": 128,
        "linear_backend": "b12x",
        "compilation_config": {
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128]
        },
        "enable_prefix_caching": False,
        "seed": 0,
        "kv_cache_dtype": "fp8",
        "limit_mm_per_prompt": {"image": 1},
        "reasoning_parser": "qwen3",
    }
    audit = options(
        kv_cache_dtype="auto",
        limit_mm_per_prompt=(("image", 1),),
        image_pixels=None,
        mm_processor_cache_gb=None,
        max_num_batched_tokens=8192,
        reasoning_parser="",
    )
    kwargs = worker.engine_kwargs(audit.to_json())
    assert "kv_cache_dtype" not in kwargs and "mm_processor_kwargs" not in kwargs
    assert "mm_processor_cache_gb" not in kwargs
    assert kwargs["max_num_batched_tokens"] == 8192
    assert kwargs["limit_mm_per_prompt"] == {"image": 1}
    assert "reasoning_parser" not in kwargs  # off when the engine table leaves it empty
    parsed = options(
        kv_cache_dtype="auto",
        limit_mm_per_prompt=(("image", 1),),
        image_pixels=None,
        mm_processor_cache_gb=None,
        reasoning_parser="qwen3",
    )
    assert worker.engine_kwargs(parsed.to_json())["reasoning_parser"] == "qwen3"


def test_mamba_state_dtype_is_opt_in() -> None:
    """The recurrent-state dtype reaches vLLM only when the engine table sets it."""
    default = options()
    assert default.mamba_ssm_cache_dtype == "auto"
    assert "mamba_ssm_cache_dtype" not in worker.engine_kwargs(default.to_json())
    half = options(mamba_ssm_cache_dtype="bfloat16")
    assert worker.engine_kwargs(half.to_json())["mamba_ssm_cache_dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="mamba_ssm_cache_dtype"):
        options(mamba_ssm_cache_dtype="int4")
    # the audit engine table carries it from the configuration to the worker options
    engine = replace(AuditConfig().engine, mamba_ssm_cache_dtype="float16")
    audit = replace(AuditConfig(), engine=engine)
    assert judge_options(audit).mamba_ssm_cache_dtype == "float16"


def _write_output(path: Path, keys: list[str]) -> None:
    path.write_text("".join(json.dumps({"key": key, "text": key}) + "\n" for key in keys))


def test_read_output_requires_every_key_exactly_once(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    _write_output(path, ["b", "a"])
    assert [row["key"] for row in read_output(path, ["a", "b"])] == ["a", "b"]
    for produced in (["a"], ["a", "b", "c"], ["a", "a", "b"]):
        _write_output(path, produced)
        with pytest.raises(RuntimeError):
            read_output(path, ["a", "b"])


def test_validate_rows() -> None:
    validate_rows([{"key": "1", "caption": "c", "image_path": "i"}])
    with pytest.raises(ValueError):
        validate_rows([{"key": "1", "caption": "c"}])
    with pytest.raises(ValueError):
        row = {"key": "1", "caption": "c", "image_path": "i"}
        validate_rows([row, dict(row)])


def test_engine_requires_a_finite_timeout(tmp_path: Path) -> None:
    def build(runtime: EngineConfig) -> VLMEngine:
        return VLMEngine(options(), tmp_path, root=tmp_path, runtime=runtime, judge_contract={})

    with pytest.raises(ValueError):
        build(EngineConfig(request_timeout_seconds=math.inf))
    with pytest.raises(ValueError):
        build(EngineConfig(hang_retries=-1))
    build(EngineConfig())


def test_the_worker_keeps_ipc_sockets_under_the_unix_path_limit(tmp_path: Path) -> None:
    python = tmp_path / "env/bin/python"
    long_tmp = "/srv/user/" + "a long project name " * 6 + "/data/interim/tmp"
    env = worker_environment(python, options(), {"PATH": "", "TMPDIR": long_tmp})
    assert env["VLLM_RPC_BASE_PATH"] == "/tmp"
    env = worker_environment(python, options(), {"PATH": "", "TMPDIR": "/scratch/tmp"})
    assert env["VLLM_RPC_BASE_PATH"] == "/scratch/tmp"


def test_the_engine_options_are_the_engine_table_and_the_audits_own_fields() -> None:
    """The engine settings are defined once, in ``EngineConfig``: every field of the options that
    is not the audit's own is a field of the table, and ``audit_options`` copies each by name."""
    own = {"model_path", "limit_mm_per_prompt", "image_pixels", "decode_budget_bytes"}
    shared = {field.name for field in fields(EngineOptions)} - own
    assert shared <= {field.name for field in fields(EngineConfig)}
    changed = {
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.5,
        "max_model_len": 10000,
        "linear_backend": "other",
        "kv_cache_dtype": "auto",
        "dtype": "float16",
        "autotune_skip_ops": ("a",),
        "enable_prefix_caching": True,
        "cudagraph_sizes": (1, 64),
        "max_num_batched_tokens": 4096,
        "mm_processor_cache_gb": 1.0,
        "v1_multiprocessing": False,
        "reasoning_parser": "",
        "mamba_ssm_cache_dtype": "float32",
    }
    assert set(changed) == shared  # a new engine field is named here, and so tested
    built = judge_options(AuditConfig(engine=replace(EngineConfig(), **changed)))
    assert {name: getattr(built, name) for name in shared} == changed
    assert (
        judge_options(AuditConfig()).reasoning_parser == EngineConfig().reasoning_parser == "qwen3"
    )
