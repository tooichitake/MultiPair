"""Loading the pinned diffusion pipelines and their admitted execution backends.

SD1.4 builds the CC3M/SS1M initial pools (its safety checker is loaded from the pinned snapshot
unless the execution option ``safety_checker`` is false: the pools are generated without it).
FLUX.2-klein-4B draws the renders (diffusers' ``Flux2KleinKVPipeline``, text only): the
official FP8 transformer is built first and handed to the pipeline, so the BF16 transformer is
never loaded; the VAE decoder is compiled and the text encoder trimmed when declared.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..utils.io import write_json
from .recipes import (
    CANONICAL_PIXELS,
    LOCAL_FILES_ONLY,
    GenerationExecutionOptions,
    GenerationSettings,
    QuantizedTransformer,
)


def pinned_snapshot(
    model_id: str,
    revision: str,
    cache_dir: Path | str,
    *,
    allow_patterns: list[str],
) -> Path:
    """The Hugging Face snapshot directory of an exact 40-character commit.

    The resolution is local-only (``LOCAL_FILES_ONLY``) and never downloads; an incomplete offline
    snapshot fails at model construction, which loads local-only too. Downloads belong to the
    resource preparation tool.
    """
    from huggingface_hub import snapshot_download

    if len(revision) != 40 or any(char not in "0123456789abcdefABCDEF" for char in revision):
        raise ValueError("An explicit 40-character model revision is required")
    revision = revision.lower()
    path = Path(
        snapshot_download(
            model_id,
            revision=revision,
            cache_dir=str(cache_dir),
            local_files_only=LOCAL_FILES_ONLY,
            allow_patterns=allow_patterns,
        )
    ).resolve()
    if path.name != revision:
        raise ValueError("Cached snapshot differs from the requested commit")
    return path


def load_generation_pipeline(
    settings: GenerationSettings,
    cache_dir: Path | str,
    *,
    execution: GenerationExecutionOptions,
) -> tuple[Any, Path]:
    """Load the declared frozen pipeline (and its execution options); returns (pipe, snapshot)."""
    if settings.backend == "sd14":
        from diffusers import StableDiffusionPipeline

        patterns = [
            "*.json",
            "*.txt",
            "tokenizer/*",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "text_encoder/model.safetensors",
            "safety_checker/model.safetensors",
        ]
        pipeline_type = StableDiffusionPipeline
    elif settings.backend == "flux2klein":
        from diffusers import Flux2KleinKVPipeline

        patterns = ["*.json", "tokenizer/*", "text_encoder/*", "vae/*", "scheduler/*"]
        if execution.transformer_variant == "bf16":
            patterns.append("transformer/*")
        pipeline_type = Flux2KleinKVPipeline
    else:
        raise ValueError("Unsupported generator backend")
    snapshot = pinned_snapshot(
        settings.model_id,
        settings.model_revision,
        cache_dir,
        allow_patterns=patterns,
    )
    options: dict[str, Any] = {
        "torch_dtype": getattr(torch, settings.dtype),
        "local_files_only": LOCAL_FILES_ONLY,
        "use_safetensors": True,
    }
    if settings.backend == "sd14" and not execution.safety_checker:
        options.update(safety_checker=None, requires_safety_checker=False)
    options.update(low_cpu_mem_usage=True, device_map=settings.device)
    if settings.backend == "flux2klein" and execution.transformer_variant != "bf16":
        options["transformer"] = quantized_transformer(
            execution.quantized(), snapshot, cache_dir, settings
        )
    pipe = pipeline_type.from_pretrained(str(snapshot), **options)
    if type(pipe.scheduler).__name__ != settings.scheduler:
        import diffusers

        scheduler_type = getattr(diffusers, settings.scheduler)
        pipe.scheduler = scheduler_type.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = apply_execution_options(pipe, settings, execution)
    return pipe, snapshot


def apply_execution_options(
    pipe: Any, settings: GenerationSettings, execution: GenerationExecutionOptions
) -> Any:
    """Apply the declared execution options that do not change recipe fields: the compiled VAE
    decoder (both pipelines) and the text-encoder trim (FLUX.2 klein). The quantized transformer
    is built during loading; the denoiser is compiled by the runner."""
    if execution.compile_vae:
        pipe.vae.decoder = torch.compile(pipe.vae.decoder, dynamic=False)
    if settings.backend == "flux2klein" and execution.trim_text_encoder:
        from .flux2_pipeline import trim_text_encoder

        trim_text_encoder(pipe)
    return pipe


def quantized_transformer(
    quantized: QuantizedTransformer,
    snapshot: Path,
    cache_dir: Path | str,
    settings: GenerationSettings,
) -> Any:
    """The official single-file quantized transformer (``GenerationExecutionOptions.quantized()``:
    the repository, commit and file the options name), on the device, in diffusers layout."""
    from .flux2_quantized import load_quantized_transformer

    repo, revision, filename = quantized
    single = (
        pinned_snapshot(
            repo,
            revision,
            cache_dir,
            allow_patterns=[filename],
        )
        / filename
    )
    return load_quantized_transformer(single, snapshot / "transformer", device=settings.device)


def metadata_json_values(value: Any) -> Any:
    """Tag nonfinite library configuration values so they survive strict JSON.

    Diffusers schedulers legitimately use infinities as disabled clipping bounds. This is only for
    library metadata, never for measured scores or generation records.
    """
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return {"nonfinite_float": "nan"}
        if math.isinf(value):
            return {"nonfinite_float": "+inf" if value > 0 else "-inf"}
        return float(value)
    if isinstance(value, dict):
        return {key: metadata_json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [metadata_json_values(item) for item in value]
    return value


def write_model_metadata(
    out_dir: Path,
    pipe: Any,
    snapshot: Path,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    pixel_execution: dict | None,
) -> None:
    """``model.json`` of a job (first pipeline load only): snapshot files, library and scheduler."""
    path = out_dir / "model.json"
    if path.is_file():
        return
    snapshot = Path(snapshot)
    files = (
        [
            {"path": item.relative_to(snapshot).as_posix(), "size_bytes": item.stat().st_size}
            for item in sorted(snapshot.rglob("*"))
            if item.is_file()
        ]
        if snapshot.is_dir()
        else []
    )
    scheduler = getattr(pipe, "scheduler", None)
    try:
        diffusers_version = metadata.version("diffusers")
    except metadata.PackageNotFoundError:
        diffusers_version = None
    write_json(
        path,
        {
            "model_id": settings.model_id,
            "requested_revision": settings.model_revision,
            "resolved_commit": snapshot.name,
            "snapshot": str(snapshot),
            "snapshot_files": files,
            "diffusers_version": diffusers_version,
            "pipeline_class": type(pipe).__name__,
            "scheduler_class": type(scheduler).__name__ if scheduler is not None else None,
            "scheduler": metadata_json_values(dict(getattr(scheduler, "config", {}) or {})),
            "dtype": settings.dtype,
            "frozen_batch_size": settings.batch_size,
            "canonical_pixels": CANONICAL_PIXELS,
            "safety_checker_present": getattr(pipe, "safety_checker", None) is not None,
            "pixel_execution": pixel_execution,
            "execution": asdict(execution),
        },
    )
