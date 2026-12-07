"""The options of the vLLM engine of the audit: what the worker is started with and the runtime
flags it must report back."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ..config import AuditConfig
from ..utils.env import resolve, snapshot_directory

# Decoded image bytes the worker holds at once, per vLLM call: a 1500-row chunk of 512 x 512
# images (1.18 GB) is decoded and sent in one call.
DECODE_BUDGET_BYTES = 2 * 1024**3
# vLLM's MambaDType: the data type of the recurrent state of linear-attention layers.
MAMBA_SSM_CACHE_DTYPES = ("auto", "float32", "float16", "bfloat16")


def default_cudagraph_sizes(max_num_seqs: int) -> tuple[int, ...]:
    """CUDA graph batch sizes covering every decode batch: 1, 2, 4, 8, then steps of 16.

    A decode step of n sequences replays the graph captured for the next size >= n; the largest
    size is ``max_num_seqs`` itself.
    """
    sizes = [size for size in (1, 2, 4, 8) if size < max_num_seqs]
    sizes += [*range(16, max_num_seqs, 16), max_num_seqs]
    return tuple(sorted(set(sizes)))


@dataclass(frozen=True)
class EngineOptions:
    """Everything the worker passes to ``vllm.LLM`` plus the worker's own staging bounds. The
    engine settings are the fields of ``[audit.engine]`` (``config.EngineConfig``, where their
    defaults live): ``audit_options`` copies them by name."""

    model_path: str
    dtype: str
    max_model_len: int
    gpu_memory_utilization: float
    max_num_seqs: int
    kv_cache_dtype: str
    linear_backend: str
    limit_mm_per_prompt: tuple[tuple[str, int], ...]
    image_pixels: tuple[int, int] | None  # (min_pixels, max_pixels); None keeps the processor's
    mm_processor_cache_gb: float | None  # None keeps the vLLM default
    autotune_skip_ops: tuple[str, ...]
    enable_prefix_caching: bool
    cudagraph_sizes: tuple[int, ...]  # () derives default_cudagraph_sizes(max_num_seqs)
    max_num_batched_tokens: int  # 0 keeps the vLLM default
    v1_multiprocessing: bool
    decode_budget_bytes: int  # decoded RGB bytes of the distinct images held at once (PIL staging)
    reasoning_parser: str  # "" leaves the parser off (Q-Judger's budget and schema need it)
    mamba_ssm_cache_dtype: str  # "auto": the model's own recurrent-state dtype

    def __post_init__(self) -> None:
        if not self.cudagraph_sizes:
            object.__setattr__(self, "cudagraph_sizes", default_cudagraph_sizes(self.max_num_seqs))
        sizes = list(self.cudagraph_sizes)
        if min(self.max_num_seqs, self.max_model_len, self.decode_budget_bytes) <= 0:
            raise ValueError("max_num_seqs, max_model_len and decode_budget_bytes must be positive")
        if self.max_num_batched_tokens < 0:
            raise ValueError("max_num_batched_tokens must be positive, or 0 for the vLLM default")
        if self.mm_processor_cache_gb is not None and self.mm_processor_cache_gb < 0:
            raise ValueError("mm_processor_cache_gb must be nonnegative (0 switches the cache off)")
        if not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must lie strictly between zero and one")
        if (
            any(type(size) is not int or size < 1 for size in sizes)
            or sizes != sorted(set(sizes))
            or sizes[-1] < self.max_num_seqs
        ):
            raise ValueError(
                "cudagraph_sizes must be strictly increasing positive integers whose largest "
                "value is at least max_num_seqs"
            )
        if self.mamba_ssm_cache_dtype not in MAMBA_SSM_CACHE_DTYPES:
            raise ValueError(f"mamba_ssm_cache_dtype must be one of {MAMBA_SSM_CACHE_DTYPES}")
        if any(not op or "," in op for op in self.autotune_skip_ops):
            raise ValueError("autotune_skip_ops must be operator names without commas")
        if self.image_pixels is not None:
            low, high = self.image_pixels
            if not 0 < low <= high:
                raise ValueError("image_pixels must be (min, max) with 0 < min <= max")

    def to_json(self) -> dict[str, Any]:
        values = asdict(self)
        values["limit_mm_per_prompt"] = dict(self.limit_mm_per_prompt)
        values["cudagraph_sizes"] = list(self.cudagraph_sizes)
        values["autotune_skip_ops"] = list(self.autotune_skip_ops)
        values["image_pixels"] = list(self.image_pixels) if self.image_pixels else None
        return values


def model_snapshot(
    root: Path, model_id: str, revision: str, cache_directory: str = "models/huggingface"
) -> Path:
    """The snapshot directory of a pinned Hugging Face model; it must be downloaded."""
    directory = snapshot_directory(resolve(root, cache_directory), model_id, revision)
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(
            f"Model snapshot {model_id}@{revision} not found at {directory}; download it into "
            f"{cache_directory} (tools/prepare_resources.py) before starting the engine"
        )
    return directory


def audit_options(config: AuditConfig, model_path: Path | str, contract: dict) -> EngineOptions:
    """The worker options of the Q-Judger audit: ``[audit.engine]`` (``mm_processor_cache_gb``
    included), one image per prompt and the judge's pixel bounds."""
    options = contract["options"]
    engine = config.engine
    if engine.max_model_len - int(options["max_new_tokens"]) < 1500:
        raise ValueError(
            "audit.engine.max_model_len must leave at least 1500 tokens for the prompt (about 900 "
            "with the image) beyond max_new_tokens"
        )
    pixels = None
    if options.get("min_pixels") is not None:
        pixels = (int(options["min_pixels"]), int(options["max_pixels"]))
    shared = {
        item.name: getattr(engine, item.name)
        for item in fields(EngineOptions)
        if hasattr(engine, item.name)
    }
    return EngineOptions(
        **shared,
        model_path=str(model_path),
        limit_mm_per_prompt=(("image", 1),),
        image_pixels=pixels,
        decode_budget_bytes=DECODE_BUDGET_BYTES,
    )


def expected_runtime_flags(options: EngineOptions) -> dict[str, str]:
    """vLLM scheduling flags set for the worker: v1 multiprocessing, batch invariance off (vLLM
    0.32 does not support it for the hybrid model's linear attention), skipped autotuning."""
    return {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "1" if options.v1_multiprocessing else "0",
        "VLLM_BATCH_INVARIANT": "0",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": ",".join(options.autotune_skip_ops),
    }
