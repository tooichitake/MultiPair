"""Generation recipes (settings and execution options) and the structure of each pipeline.

The initial pools of CC3M/SS1M follow SynC and use SD1.4; the renders draw a caption with
FLUX.2-klein-4B (4 steps, no guidance: the model is step-distilled). Every image, pool or render,
is 512 x 512 so training sees one resolution. The values come from the configuration
(``[sd_pool]``, ``[render]`` and their ``_execution`` sections; defaults live in ``config``
only); every resolved value enters the image identities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any, NamedTuple

from ..config import GenerationConfig, GenerationExecutionConfig

JPEG_QUALITY = 95  # canonical JPEG settings of every stored picture
JPEG_SUBSAMPLING = 0  # 4:4:4
# CPU memory for decoded images waiting to be written while the next batch runs.
WRITE_QUEUE_BYTES = 256 * 1024**2
# Canonical pixels of every generated image.
CANONICAL_PIXELS = {
    "format": "JPEG",
    "mode": "RGB",
    "quality": JPEG_QUALITY,
    "subsampling": JPEG_SUBSAMPLING,
}
# FLUX.2 klein's transformer blocks are compiled with torch.compile's default mode.
COMPILE_MODE = "default"
# Pinned snapshots are read from the local model cache and never downloaded by a run (the resource
# preparation tool fetches them).
LOCAL_FILES_ONLY = True


@dataclass(frozen=True)
class Recipe:
    """Structure of a supported pipeline (add one with a branch in ``backends``)."""

    denoiser: str  # attribute of the pipeline that torch.compile / TensorRT replace
    attempt_policies: tuple[str, ...]


RECIPES = {
    "sd14": Recipe(denoiser="unet", attempt_policies=("initial",)),
    "flux2klein": Recipe(denoiser="transformer", attempt_policies=("selective",)),
}


class QuantizedTransformer(NamedTuple):
    repo: str
    revision: str
    filename: str


@dataclass(frozen=True)
class GenerationSettings(GenerationConfig):
    """The frozen recipe of one generation job: a ``[sd_pool]`` or ``[render]`` section and its
    attempt policy (every field enters seeds and image identities).

    ``attempt_policy`` is ``initial`` for the SD1.4 pools (up to ``max_attempts_per_caption``
    tries of an unchanged caption) or ``selective`` for the renders (one attempt per request).
    """

    attempt_policy: str = "selective"

    @classmethod
    def from_config(
        cls, config: GenerationConfig, *, attempt_policy: str = "selective"
    ) -> GenerationSettings:
        """Settings of a ``[sd_pool]`` or ``[render]`` section, validated.

        The SD1.4 pools pass ``attempt_policy="initial"``; the renders keep ``selective``.
        """
        values = {item.name: getattr(config, item.name) for item in fields(config)}
        settings = cls(**values, attempt_policy=attempt_policy)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.variant or self.device not in {"cuda", "cuda:0"}:
            raise ValueError("Generation loads the snapshot's plain weights and requires CUDA")
        if self.backend not in RECIPES:
            raise ValueError(f"The generator backend must be one of {sorted(RECIPES)}")
        recipe = RECIPES[self.backend]
        if self.attempt_policy not in recipe.attempt_policies:
            raise ValueError(
                f"The {self.backend} backend supports attempt policies {recipe.attempt_policies}"
            )
        for label in ("model_id", "model_revision", "scheduler"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} must be a nonempty string")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be float16, bfloat16 or float32")
        guidance = self.guidance_scale
        if (
            isinstance(guidance, bool)
            or not isinstance(guidance, (int, float))
            or not math.isfinite(guidance)
            or guidance < 0
        ):
            raise ValueError("guidance_scale must be a finite nonnegative number")
        if self.attempt_policy == "selective" and self.max_attempts_per_caption != 1:
            raise ValueError("Selective generation issues one attempt per request")
        for label in (
            "width",
            "height",
            "num_inference_steps",
            "batch_size",
            "max_attempts_per_caption",
            "max_sequence_length",
        ):
            value = getattr(self, label)
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if self.width % 8 or self.height % 8:
            raise ValueError("Image dimensions must be divisible by eight")
        if type(self.base_seed) is not int or not 0 <= self.base_seed < 2**63:
            raise ValueError("base_seed must be a nonnegative 63-bit integer")


@dataclass(frozen=True)
class GenerationExecutionOptions(GenerationExecutionConfig):
    """An ``_execution`` section with its checks: choices that leave the frozen recipe fields
    unchanged.

    Compiling FLUX.2 klein's transformer blocks or the VAE decoder, a quantized transformer and
    SD1.4's TensorRT UNet may change pixels and therefore enter the image identities
    (``pixel_identity``). Writer overlap and the batch partition only change scheduling.
    """

    @classmethod
    def from_config(cls, config: GenerationExecutionConfig) -> GenerationExecutionOptions:
        return cls(**{item.name: getattr(config, item.name) for item in fields(cls)})

    def effective_settings(self, settings: GenerationSettings) -> GenerationSettings:
        """Apply the execution-only batch partition; the frozen recipe fields stay untouched."""
        if self.batch_size is None:
            return settings
        return replace(settings, batch_size=self.batch_size)

    def quantized(self) -> QuantizedTransformer | None:
        """The quantized transformer file these options name (None for ``bf16``). The model is named
        by the three ``transformer_*`` fields, so a child process needs no registration."""
        if self.transformer_variant == "bf16":
            return None
        return QuantizedTransformer(
            self.transformer_repo, self.transformer_revision, self.transformer_file
        )

    def _validate_transformer(self) -> None:
        explicit = (self.transformer_repo, self.transformer_revision, self.transformer_file)
        if any(explicit) and not all(explicit):
            raise ValueError(
                "transformer_repo, transformer_revision and transformer_file are set together"
            )
        if all(explicit):
            revision = self.transformer_revision
            if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
                raise ValueError("transformer_revision must be a 40-character lowercase commit")
            if not self.transformer_file.endswith(".safetensors"):
                raise ValueError("transformer_file must be a .safetensors file")
            if self.transformer_variant == "bf16":
                raise ValueError("A transformer file needs a quantized transformer_variant")
            if not self.transformer_variant:
                raise ValueError("transformer_variant names the quantized transformer")
        elif self.transformer_variant != "bf16":
            raise ValueError("A quantized transformer_variant names its transformer file")

    def validate(self, settings: GenerationSettings) -> None:
        flags = (self.writer_overlap, self.compile_denoiser, self.compile_vae)
        if any(type(flag) is not bool for flag in (*flags, self.trim_text_encoder)):
            raise ValueError("Generation execution flags must be explicit booleans")
        if self.batch_size is not None and (
            type(self.batch_size) is not int or self.batch_size < 1
        ):
            raise ValueError("The execution batch partition must be a positive integer")
        self._validate_transformer()
        if self.torch_threads is not None and (
            type(self.torch_threads) is not int or not 1 <= self.torch_threads <= 64
        ):
            raise ValueError("torch_threads must be None or an integer from 1 to 64")
        if self.denoiser_runtime not in {"torch", "tensorrt"}:
            raise ValueError("denoiser_runtime must be torch or tensorrt")
        if (
            type(self.tensorrt_workspace_gib) is not int
            or not 1 <= self.tensorrt_workspace_gib <= 24
        ):
            raise ValueError("tensorrt_workspace_gib must be an integer from 1 to 24")
        if self.tensorrt_engine_directory is not None and (
            type(self.tensorrt_engine_directory) is not str or not self.tensorrt_engine_directory
        ):
            raise ValueError("tensorrt_engine_directory must be None or a non-empty relative path")
        if self.denoiser_runtime == "tensorrt" and settings.backend != "sd14":
            raise ValueError("The TensorRT denoiser applies to sd14 only")
        if settings.backend != "flux2klein" and (
            self.compile_denoiser or self.trim_text_encoder or self.transformer_variant != "bf16"
        ):
            raise ValueError(
                "compile_denoiser, trim_text_encoder and transformer_variant apply to flux2klein "
                "only"
            )
        # Two PIL batches plus one RGB conversion, image and codec working buffer.
        # This bounds CPU publication pixels, not model memory.
        peak_pixels = (2 * settings.batch_size + 3) * settings.width * settings.height * 4
        if self.writer_overlap and peak_pixels > WRITE_QUEUE_BYTES:
            raise ValueError("Two generation pixel batches exceed the bounded CPU writer allowance")

    def pixel_identity(self, settings: GenerationSettings) -> dict[str, Any] | None:
        """Runtime identity of the execution options that may change pixels (None: eager BF16)."""
        if not (
            self.compile_denoiser
            or self.compile_vae
            or self.transformer_variant != "bf16"
            or self.denoiser_runtime != "torch"
        ):
            return None
        import torch

        denoiser = RECIPES[settings.backend].denoiser
        identity: dict[str, Any] = {
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        }
        if self.denoiser_runtime == "tensorrt":
            from importlib.metadata import version as installed

            identity.update(
                backend="torch-tensorrt",
                target=denoiser,
                precision="float16",
                torch_tensorrt=installed("torch_tensorrt"),
                tensorrt=installed("tensorrt-cu13"),
                static_batch=2 * settings.batch_size,
                min_block_size=1,
                workspace_gib=self.tensorrt_workspace_gib,
            )
        if self.compile_denoiser:
            identity.update(backend="torch.compile", target="transformer blocks", mode=COMPILE_MODE)
        if self.compile_vae:
            identity["compile_vae"] = {"target": "vae.decoder", "dynamic": False}
        if self.transformer_variant != "bf16":
            quantized = self.quantized()
            identity["transformer_variant"] = {
                "name": self.transformer_variant,
                "repo": quantized.repo,
                "revision": quantized.revision,
            }
        return identity
