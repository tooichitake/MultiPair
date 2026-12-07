"""The SD1.4 UNet as a static-batch Torch-TensorRT FP16 engine, loaded by the SD1.4 pictures of a
generated pool and of the SD1.4 redraw arm (the SD pools of CC3M and SS1M were generated with it
and their image identities name it)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from .recipes import (
    GenerationExecutionOptions,
    GenerationSettings,
)


class _StaticUnet(torch.nn.Module):
    """The UNet call TensorRT compiles: (sample, timestep, encoder_hidden_states) -> noise."""

    def __init__(self, unet: torch.nn.Module) -> None:
        super().__init__()
        self.unet = unet

    def forward(
        self, sample: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.unet(sample, timestep, encoder_hidden_states, return_dict=False)[0]


class _TensorRTUnet(torch.nn.Module):
    """Drop-in for ``pipe.unet``: the engine for the static batch, the original UNet otherwise."""

    def __init__(
        self,
        unet: torch.nn.Module,
        engine: Any,
        rows: int,
        context_shape: torch.Size,
        timestep_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        # Not registered: the original UNet keeps its own identity.
        object.__setattr__(self, "_unet", unet)
        object.__setattr__(self, "_tensorrt_engine", engine)
        self._rows, self._context_shape, self._timestep_dtype = rows, context_shape, timestep_dtype

    def __getattr__(self, name: str) -> Any:
        # config, dtype, device ... come from the original UNet.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._unet, name)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *args: Any,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Any:
        plain = not args and all(value is None for value in kwargs.values())
        if (
            plain
            and sample.shape[0] == self._rows
            and encoder_hidden_states.shape == self._context_shape
        ):
            output = self._tensorrt_engine(
                sample,
                torch.as_tensor(timestep, device=sample.device).to(self._timestep_dtype),
                encoder_hidden_states,
            )
            if not return_dict:
                return (output,)
            from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput

            return UNet2DConditionOutput(sample=output)
        return self._unet(
            sample, timestep, encoder_hidden_states, *args, return_dict=return_dict, **kwargs
        )


def engine_key(
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    *,
    rows: int,
    latent: tuple[int, int],
    versions: dict[str, str],
    gpu: str,
) -> str:
    """The cache key of an engine: everything that changes its bytes or decides that a saved one
    can run here (model revision, library and CUDA versions, the GPU, shapes, precision, workspace).
    An engine built under other versions or on another GPU has another key, so it is never loaded
    and a new one is built next to it."""
    fields = {
        "model": settings.model_id,
        "revision": settings.model_revision,
        **versions,
        "gpu": gpu,
        "rows": rows,
        "latent": list(latent),
        "precision": "float16",
        "workspace_gib": execution.tensorrt_workspace_gib,
    }
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]


def install_tensorrt_unet(
    pipe: Any,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    root: Path | str,
) -> None:
    """Replace the UNet call by a static-batch Torch-TensorRT FP16 engine (SD1.4).

    The engine takes (sample, timestep, encoder_hidden_states) for 2 x batch_size rows
    (classifier-free guidance). Any other call, for example a retry of few captions or a partition
    tail, runs the original UNet. With ``tensorrt_engine_directory`` the engine is saved once under
    a key of the model revision, library versions and shapes and reloaded afterwards, so a resumed
    run executes the same engine bytes instead of a fresh build.
    """
    import tensorrt
    import torch_tensorrt

    unet = pipe.unet
    rows = 2 * settings.batch_size
    height, width = settings.height // 8, settings.width // 8
    device = next(unet.parameters()).device
    example = [
        torch.zeros(
            rows, unet.config.in_channels, height, width, dtype=torch.float16, device=device
        ),
        torch.tensor(999, device=device),
        torch.zeros(
            rows,
            pipe.tokenizer.model_max_length,
            unet.config.cross_attention_dim,
            dtype=torch.float16,
            device=device,
        ),
    ]

    major, minor = torch.cuda.get_device_capability(device)
    key = engine_key(
        settings,
        execution,
        rows=rows,
        latent=(height, width),
        versions={
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "torch_tensorrt": torch_tensorrt.__version__,
            "tensorrt": tensorrt.__version__,
        },
        gpu=f"{torch.cuda.get_device_name(device)} sm_{major}{minor}",
    )
    cache = (
        Path(root) / execution.tensorrt_engine_directory / f"unet-{key}.ep"
        if execution.tensorrt_engine_directory
        else None
    )
    engine = None
    with torch.inference_mode():
        if cache is not None and cache.is_file():
            engine = torch.export.load(str(cache)).module()
        if engine is None:
            engine = torch_tensorrt.compile(
                _StaticUnet(unet).eval(),
                ir="dynamo",
                inputs=example,
                enabled_precisions={torch.float16},
                use_explicit_typing=False,
                min_block_size=1,
                truncate_double=True,
                cache_built_engines=False,
                workspace_size=execution.tensorrt_workspace_gib * 2**30,
            )
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(f".{os.getpid()}.tmp")
                torch_tensorrt.save(
                    engine, str(temporary), inputs=example, output_format="exported_program"
                )
                os.replace(temporary, cache)
    pipe.unet = _TensorRTUnet(unet, engine, rows, example[2].shape, example[1].dtype)
