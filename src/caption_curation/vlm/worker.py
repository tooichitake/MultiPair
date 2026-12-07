"""Persistent vLLM worker: one model load, many request files.

The parent (``caption_curation.vlm.engine.VLMEngine``) starts it in its own process group as::

    python -m caption_curation.vlm.worker --root ROOT --engine-config ENGINE.json --response-fd N

Protocol:

* stdin carries one JSON command per line, ``{"id", "kind", "input", "output", "options"}`` with
  ``kind`` ``judge``, or ``{"shutdown": true}``;
* the response descriptor carries ``{"state": "ready", ...}`` once the model is loaded and then one
  ``{"id", "state": "complete", "rows"}`` or ``{"id", "error"}`` line per command, so vLLM's own
  logging (stdout/stderr) can never corrupt a protocol message;
* every command reads the request JSONL ``input`` and writes ``output`` plus
  ``output + ".meta.json"`` (timings, token counts, whole-device GPU memory before and after the
  batch). Both are transport files: written with a rename, without fsync (the parent commits the
  results). The ready message carries the load-time facts (vLLM version, runtime flags, memory
  after the load, page-cache drops of the weights).

Request rows (the one kind is the post-hoc judge):

* ``judge``: ``{key, caption, image_path}`` -> ``{key, raw, output_tokens, prompt_tokens,
  finish_reason}``; the post-hoc judge prompt and decoding of ``options["contract"]``
  (``caption_curation/audit/judges.py``, ``qjudger.py``), in image-bounded blocks of one
  blocking chat call each (the batch composition of the post-hoc judge).

Imports: at module level only what touches no GPU library (the standard library, ``utils.io`` with
numpy, ``audit.judges``). vLLM and PIL are imported inside the functions that need them, so nothing
initializes CUDA before vLLM spawns its engine processes, and the tests can import this module and
inject a fake LLM through ``build_llm`` / ``make_sampling_params``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from ..audit import judges
from ..utils.io import atomic_write, json_dumps, read_jsonl, write_jsonl

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams

RUNTIME_KEYS = (
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "VLLM_BATCH_INVARIANT",
    "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS",
    "OMP_NUM_THREADS",
    "MAX_JOBS",
    "HF_HUB_OFFLINE",
)
MIB = 1024**2


# --------------------------------------------------------------------------------------------------
# Engine construction (the only places that import vLLM)
# --------------------------------------------------------------------------------------------------


def engine_kwargs(config: dict) -> dict[str, Any]:
    """``vllm.LLM`` keyword arguments from the engine configuration written by the parent.

    ``enable_prefix_caching`` is always passed explicitly: vLLM 0.32 enables it by default, which
    doubles the per-sequence state cache of the hybrid (GDN) models.
    """
    kwargs: dict[str, Any] = {
        "model": config["model_path"],
        "dtype": config["dtype"],
        "max_model_len": int(config["max_model_len"]),
        "gpu_memory_utilization": float(config["gpu_memory_utilization"]),
        "max_num_seqs": int(config["max_num_seqs"]),
        "linear_backend": config["linear_backend"],
        "compilation_config": {"cudagraph_capture_sizes": list(config["cudagraph_sizes"])},
        "enable_prefix_caching": bool(config["enable_prefix_caching"]),
        "seed": 0,
    }
    if config["kv_cache_dtype"] != "auto":
        kwargs["kv_cache_dtype"] = config["kv_cache_dtype"]
    if config.get("limit_mm_per_prompt"):
        kwargs["limit_mm_per_prompt"] = dict(config["limit_mm_per_prompt"])
    if config.get("image_pixels"):
        low, high = config["image_pixels"]
        kwargs["mm_processor_kwargs"] = {"min_pixels": int(low), "max_pixels": int(high)}
    if config.get("mm_processor_cache_gb") is not None:
        kwargs["mm_processor_cache_gb"] = float(config["mm_processor_cache_gb"])
    if int(config.get("max_num_batched_tokens") or 0) > 0:
        kwargs["max_num_batched_tokens"] = int(config["max_num_batched_tokens"])
    if config.get("reasoning_parser"):
        kwargs["reasoning_parser"] = config["reasoning_parser"]
    if config.get("mamba_ssm_cache_dtype", "auto") != "auto":
        kwargs["mamba_ssm_cache_dtype"] = config["mamba_ssm_cache_dtype"]
    return kwargs


def build_llm(kwargs: dict[str, Any]) -> LLM:
    from vllm import LLM

    return LLM(**kwargs)


def make_sampling_params(spec: dict[str, Any]) -> SamplingParams:
    """A plain sampling spec -> ``vllm.SamplingParams`` (a ``json_schema`` key becomes the
    structured-output constraint of the judge's answer, applied after its reasoning when the
    engine has a reasoning parser)."""
    from vllm import SamplingParams

    spec = dict(spec)
    if "json_schema" in spec:
        from vllm.sampling_params import StructuredOutputsParams

        spec["structured_outputs"] = StructuredOutputsParams(json=spec.pop("json_schema"))
    return SamplingParams(**spec)


def run_chat(
    llm: LLM, conversations: list, sampling: SamplingParams, *, enable_thinking: bool
) -> list:
    """One blocking ``LLM.chat`` call; the requests keep their submission order in the result."""
    return llm.chat(
        conversations,
        sampling,
        use_tqdm=False,
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )


# --------------------------------------------------------------------------------------------------
# Resource observations
# --------------------------------------------------------------------------------------------------


def gpu_memory_observation(phase: str) -> dict[str, Any]:
    """Whole-device free/used memory from ``nvidia-smi`` (not one allocator's counters).

    Recorded only: a missing tool or an unexpected answer is written as ``error`` and never stops
    the run. With several visible devices the first ``CUDA_VISIBLE_DEVICES`` entry is queried.
    """
    observation: dict[str, Any] = {
        "phase": phase,
        "time_unix": time.time(),
        "source": "nvidia-smi whole-device memory",
    }
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.free,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        command += ["--id", visible.split(",")[0].strip()]
    try:
        completed = subprocess.run(command, text=True, capture_output=True, check=True, timeout=15)
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        fields = [value.strip() for value in lines[0].split(",")]
        observation.update(
            devices_reported=len(lines),
            device_index=fields[0],
            device_uuid=fields[1],
            cuda_free_bytes=int(fields[2]) * MIB,
            cuda_used_bytes=int(fields[3]) * MIB,
            cuda_total_bytes=int(fields[4]) * MIB,
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        observation["error"] = f"{type(error).__name__}: {error}"
    print(json.dumps({"resource_observation": observation}), flush=True)  # noqa: T201  (IPC)
    return observation


def drop_weight_cache(model_path: Path | str) -> list[dict[str, Any]]:
    """Drop the page cache of the model's ``*.safetensors`` files after the load.

    The weights are on the GPU by then; on a 32 GB host the cached copy (about 20 GB for a 27B
    NVFP4 model) would otherwise compete with everything else. Snapshot files are symlinks into
    ``blobs``; ``os.open`` follows them.
    """
    dropped: list[dict[str, Any]] = []
    if not hasattr(os, "posix_fadvise"):
        return dropped
    for file in sorted(Path(model_path).rglob("*.safetensors")):
        try:
            descriptor = os.open(file, os.O_RDONLY)
            try:
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(descriptor)
            dropped.append({"file": file.name, "bytes": file.stat().st_size})
        except OSError as error:
            dropped.append({"file": file.name, "error": f"{type(error).__name__}: {error}"})
    return dropped


# --------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------


def resolve_image(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def image_blocks(
    rows: Sequence[dict], root: Path, budget_bytes: int
) -> Iterator[tuple[list[dict], dict[str, Any]]]:
    """Yield ``(rows, images)`` blocks whose distinct decoded RGB images fit in ``budget_bytes``.

    Rows that share an image path share one decoded image. Each block's images are closed after
    the consumer has submitted (and, with the blocking chat call, finished) the block, so the
    staging memory stays bounded however many rows a request file has.
    """
    from ..utils.memory import open_image_uncached

    block: list[dict] = []
    images: dict[str, Any] = {}
    used = 0
    try:
        for row in rows:
            path = row["image_path"]
            if path not in images:
                source = open_image_uncached(resolve_image(root, path))
                try:
                    size = source.width * source.height * 3
                    if block and used + size > budget_bytes:
                        yield block, images
                        _close_images(images)
                        block, images, used = [], {}, 0
                    image = source.convert("RGB")
                    image.load()
                finally:
                    source.close()  # convert() copies, so the source can be closed
                images[path] = image
                used += size
            block.append(row)
        if block:
            yield block, images
    finally:
        _close_images(images)


def _close_images(images: dict[str, Any]) -> None:
    for image in images.values():
        image.close()
    images.clear()


# --------------------------------------------------------------------------------------------------
# The judge request
# --------------------------------------------------------------------------------------------------


@dataclass
class WorkerState:
    llm: Any
    config: dict
    root: Path
    load_seconds: float = 0.0
    observations: list[dict] = field(default_factory=list)
    weight_cache: list[dict] = field(default_factory=list)
    batches: int = 0


def _prompt_tokens(output: Any) -> int:
    return len(getattr(output, "prompt_token_ids", None) or [])


def handle_judge(state: WorkerState, rows: list[dict], options: dict) -> tuple[list, dict]:
    """Post-hoc judge requests with the prompt and decoding of ``options["contract"]``."""
    contract = options["contract"]
    asked = contract["options"]
    if (asked.get("thinking_token_budget") is not None or asked.get("constrained_json")) and not (
        state.config.get("reasoning_parser")
    ):
        # Without the reasoning parser vLLM would apply the answer schema from the first token
        # (the model could not think first) and has no thinking budget to enforce.
        raise ValueError(
            "judge options thinking_token_budget and constrained_json need the engine option "
            'reasoning_parser (for Q-Judger: [audit.engine] reasoning_parser = "qwen3")'
        )
    parameters = make_sampling_params(judges.judge_sampling(contract))

    def messages(row: dict, image: Any) -> list:
        system, before, after = judges.judge_messages(contract, row["caption"])
        content = [{"type": "text", "text": before}] if before else []
        content.append({"type": "image_pil", "image_pil": image})
        if after:
            content.append({"type": "text", "text": after})
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def record(row: dict, output: Any) -> dict:
        completion = output.outputs[0]
        return {
            "key": row["key"],
            "raw": completion.text,
            "output_tokens": len(completion.token_ids),
            "prompt_tokens": _prompt_tokens(output),
            "finish_reason": completion.finish_reason,
        }

    thinking = bool(contract["options"]["enable_thinking"])
    produced: list[dict] = []
    generate_seconds = decode_seconds = 0.0
    blocks = peak = 0
    begin = time.perf_counter()
    for block, images in image_blocks(rows, state.root, int(state.config["decode_budget_bytes"])):
        decode_seconds += time.perf_counter() - begin
        peak = max(peak, sum(image.width * image.height * 3 for image in images.values()))
        conversations = [messages(row, images[row["image_path"]]) for row in block]
        started = time.perf_counter()
        outputs = run_chat(state.llm, conversations, parameters, enable_thinking=thinking)
        generate_seconds += time.perf_counter() - started
        if len(outputs) != len(block):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(block)} requests")
        produced.extend(record(row, output) for row, output in zip(block, outputs, strict=True))
        blocks += 1
        begin = time.perf_counter()
    stats = {
        "generate_seconds": generate_seconds,
        "decode_seconds": decode_seconds,
        "blocks": blocks,
        "peak_decoded_bytes": peak,
    }
    stats.update(judge=contract["judge"], judge_options=contract["options"])
    return produced, stats


# --------------------------------------------------------------------------------------------------
# Commands and the serve loop
# --------------------------------------------------------------------------------------------------


def observed_runtime_flags() -> dict[str, str | None]:
    """The scheduling and build flags this process actually sees."""
    return {key: os.environ.get(key) for key in RUNTIME_KEYS}


def vllm_version() -> str | None:
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def handle_command(state: WorkerState, command: dict) -> dict:
    """Run one request file and publish its output and meta sidecar; return the meta record."""
    if command["kind"] != "judge":
        raise ValueError(f"Unknown request kind {command['kind']!r}; expected 'judge'")
    rows = list(read_jsonl(command["input"]))
    keys = [row["key"] for row in rows]
    before = gpu_memory_observation(f"before_batch_{state.batches}")
    started = time.perf_counter()
    produced, stats = handle_judge(state, rows, command.get("options") or {})
    wall = time.perf_counter() - started
    after = gpu_memory_observation(f"after_batch_{state.batches}")
    if [row["key"] for row in produced] != keys:
        raise RuntimeError("The worker produced a different key sequence than it was given")
    state.observations += [before, after]
    output_tokens = sum(row.get("output_tokens", 1) for row in produced)
    prompt_tokens = sum(row.get("prompt_tokens", 0) for row in produced)
    meta = {
        "id": command["id"],
        "kind": "judge",
        "rows": len(produced),
        "batch_index": state.batches,
        "wall_seconds": wall,
        **stats,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / wall if wall > 0 else None,
        "rows_per_second": len(produced) / wall if wall > 0 else None,
        "load_seconds": state.load_seconds,
        "memory_observations": [before, after],
        "memory_observation_scope": "nvidia-smi before and after the batch (not a peak trace)",
        "options": command.get("options") or {},
    }
    # Transport files: complete when the parent reads them, no fsync (the parent commits results).
    write_jsonl(command["output"], produced, durable=False)
    atomic_write(
        str(command["output"]) + ".meta.json", (json_dumps(meta) + "\n").encode(), durable=False
    )
    state.batches += 1
    return meta


def respond(responses: TextIO, message: dict) -> None:
    responses.write(json.dumps(message) + "\n")
    responses.flush()


def serve(state: WorkerState, commands: Iterable[str], responses: TextIO) -> None:
    """Announce readiness, then answer every command until shutdown or end of input.

    A failed command is reported on the response channel and then re-raised: after a CUDA or
    engine error the process is not trusted for further requests, the parent tears it down.
    """
    respond(
        responses,
        {
            "state": "ready",
            "load_seconds": state.load_seconds,
            "vllm": vllm_version(),
            "python": platform.python_version(),
            "model_path": state.config["model_path"],
            "engine_kwargs": {
                key: value for key, value in engine_kwargs(state.config).items() if key != "model"
            },
            "runtime_environment": observed_runtime_flags(),
            "memory_after_load": state.observations[0] if state.observations else None,
            "weight_cache_dropped": state.weight_cache,
        },
    )
    for line in commands:
        if not line.strip():
            continue
        command = json.loads(line)
        if command.get("shutdown"):
            return
        try:
            meta = handle_command(state, command)
        except BaseException as error:
            traceback.print_exc()
            respond(
                responses, {"id": command.get("id"), "error": f"{type(error).__name__}: {error}"}
            )
            raise
        print(json.dumps({"batch": command["id"], "rows": meta["rows"]}), flush=True)  # noqa: T201
        respond(responses, {"id": command["id"], "state": "complete", "rows": meta["rows"]})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", required=True, help="base directory of relative image paths")
    parser.add_argument("--engine-config", required=True, help="JSON written by the parent")
    parser.add_argument("--response-fd", type=int, required=True, help="protocol response pipe")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # The response pipe must not leak into vLLM's engine-core processes: a lingering copy would
    # hide the worker's exit from the parent.
    os.set_inheritable(args.response_fd, False)
    config = json.loads(Path(args.engine_config).read_text(encoding="utf-8"))
    started = time.perf_counter()
    llm = build_llm(engine_kwargs(config))
    state = WorkerState(llm=llm, config=config, root=Path(args.root).resolve())
    state.load_seconds = time.perf_counter() - started
    state.weight_cache = drop_weight_cache(config["model_path"])
    state.observations.append(gpu_memory_observation("after_model_load"))
    with os.fdopen(args.response_fd, "w", buffering=1, encoding="utf-8") as responses:
        serve(state, sys.stdin, responses)


if __name__ == "__main__":
    main()
