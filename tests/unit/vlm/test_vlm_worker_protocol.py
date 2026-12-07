"""Worker request/response files and the serve loop, in-process with a fake LLM."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from caption_curation.audit.judges import judge_contract
from caption_curation.config import AuditConfig
from caption_curation.vlm import worker
from caption_curation.vlm.options import audit_options
from caption_curation.vlm.process import SOURCE_DIRECTORY
from fakes.llm import FakeLLM


@pytest.fixture(autouse=True)
def no_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "make_sampling_params", dict)
    monkeypatch.setattr(
        worker, "gpu_memory_observation", lambda phase: {"phase": phase, "error": "test"}
    )


def _image(path: Path, color: tuple[int, int, int], size: int = 64) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color).save(path, format="JPEG", quality=95)
    return path.name


def _state(tmp_path: Path, **config) -> tuple[worker.WorkerState, FakeLLM]:
    llm = FakeLLM()
    audit = AuditConfig()
    contract = judge_contract(audit.judge_options)
    options = audit_options(audit, tmp_path / "model", contract)
    engine = replace(options, **{"reasoning_parser": "", **config}).to_json()
    state = worker.WorkerState(llm=llm, config=engine, root=tmp_path)
    state.observations.append({"phase": "after_model_load"})
    return state, llm


def _write_rows(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _serve(state: worker.WorkerState, commands: list[dict]) -> list[dict]:
    responses = io.StringIO()
    worker.serve(state, [json.dumps(command) + "\n" for command in commands], responses)
    return [json.loads(line) for line in responses.getvalue().splitlines()]


def test_judge_round_trip_uses_the_contract(tmp_path: Path) -> None:
    state, llm = _state(tmp_path)
    contract = judge_contract({"max_new_tokens": 8192})
    image = _image(tmp_path / "j.jpg", (1, 2, 3))
    rows = [{"key": "k", "caption": "a dog on a sofa", "image_path": image}]
    target = tmp_path / "judge.jsonl"
    command = {
        "id": "j",
        "kind": "judge",
        "input": _write_rows(tmp_path / "judge-in.jsonl", rows),
        "output": str(target),
        "options": {"contract": contract},
    }
    responses = _serve(state, [command, {"shutdown": True}])
    assert responses[0]["state"] == "ready"
    assert responses[0]["engine_kwargs"]["enable_prefix_caching"] is False
    assert responses[1] == {"id": "j", "state": "complete", "rows": 1}
    produced = json.loads(target.read_text())
    assert produced["key"] == "k" and produced["raw"].startswith("echo ")
    call = llm.calls[0]
    assert call["chat_template_kwargs"] == {"enable_thinking": True}
    assert call["sampling"] == {
        "temperature": 0.0,
        "max_tokens": 8192,
        "top_k": 1,
        "top_p": 1.0,
        "repetition_penalty": 1.05,
        "seed": 42,
    }
    system, user = call["conversations"][0]
    assert system["content"].startswith("You are an expert evaluator")
    assert [part["type"] for part in user["content"]] == ["text", "image_pil", "text"]
    assert "a dog on a sofa" in user["content"][0]["text"]


def test_failed_command_reports_then_raises(tmp_path: Path) -> None:
    state, _ = _state(tmp_path)
    row = {"key": "x", "caption": "a dog", "image_path": _image(tmp_path / "x.jpg", (0, 0, 0))}
    source = _write_rows(tmp_path / "in.jsonl", [row])
    responses = io.StringIO()
    command = {"id": "bad", "kind": "unknown", "input": source, "output": str(tmp_path / "o")}
    with pytest.raises(ValueError):
        worker.serve(state, [json.dumps(command)], responses)
    lines = [json.loads(line) for line in responses.getvalue().splitlines()]
    assert lines[-1]["id"] == "bad" and "Unknown request kind" in lines[-1]["error"]
    assert not (tmp_path / "o").exists()


def test_memory_observation_never_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # the real function, with a fake nvidia-smi

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    observation = worker.gpu_memory_observation("after_model_load")
    assert (
        observation["phase"] == "after_model_load" and "FileNotFoundError" in observation["error"]
    )

    def answer(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="0, GPU-1, 1000, 31000, 32000\n")

    monkeypatch.setattr(subprocess, "run", answer)
    observation = worker.gpu_memory_observation("before_batch_0")
    assert observation["cuda_free_bytes"] == 1000 * 1024**2
    assert observation["cuda_total_bytes"] == 32000 * 1024**2
    assert "error" not in observation


def test_drop_weight_cache(tmp_path: Path) -> None:
    (tmp_path / "blobs").mkdir()
    blob = tmp_path / "blobs" / "abc"
    blob.write_bytes(b"x" * 100)
    (tmp_path / "model-00001.safetensors").symlink_to(blob)
    (tmp_path / "config.json").write_text("{}")
    dropped = worker.drop_weight_cache(tmp_path)
    assert dropped == [{"file": "model-00001.safetensors", "bytes": 100}]


def test_importing_the_worker_loads_no_gpu_library() -> None:
    """vLLM spawns its engine processes after the worker's imports: CUDA is untouched until then."""
    code = (
        "import sys; import caption_curation.vlm.worker; "
        "print([m for m in ('torch', 'vllm', 'PIL', 'torch_tensorrt') if m in sys.modules])"
    )
    env = {**os.environ, "PYTHONPATH": str(SOURCE_DIRECTORY)}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_the_budget_and_the_constrained_answer_need_the_reasoning_parser(tmp_path: Path) -> None:
    image = _image(tmp_path / "j.jpg", (1, 2, 3))
    rows = [{"key": "k", "caption": "a dog", "image_path": image}]
    for asked in ({"thinking_token_budget": 3000}, {"constrained_json": True}):
        contract = judge_contract(asked)
        state, _ = _state(tmp_path)  # no reasoning parser
        with pytest.raises(ValueError, match="reasoning_parser"):
            worker.handle_judge(state, rows, {"contract": contract})
        state, llm = _state(tmp_path, reasoning_parser="qwen3")
        worker.handle_judge(state, rows, {"contract": contract})
        sampling = llm.calls[0]["sampling"]
        assert sampling.get("thinking_token_budget") == 3000 or "json_schema" in sampling
