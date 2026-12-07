"""Official FLUX.2 klein FP8 transformers for Flux2Transformer2DModel.

The official single files use the ComfyUI mixed-precision layout (the quantized linears, everything
else bf16); an fp8 layer holds weight e4m3 [N, K], weight_scale fp32 [] and input_scale fp32 []
(static activation scale). Activations are quantized on the fly as in comfy-kitchen's eager
reference; the kernel is torch._scaled_mm on sm_120. FP8 changes pixels relative to bf16; it is the
execution this FP8 stack admits. Importing this module registers one custom operator; it is
imported only when the FP8 transformer is requested. (No ``from __future__ import annotations``:
torch.library.custom_op infers the operator schema from the runtime annotations.)
"""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

FP8_MAX = 448.0

_DOUBLE_ATTENTION = {
    ("img", "qkv"): "attn.to_qkv",
    ("txt", "qkv"): "attn.to_added_qkv",
    ("img", "proj"): "attn.to_out.0",
    ("txt", "proj"): "attn.to_add_out",
}
_DOUBLE_MLP = {"0": "linear_in", "2": "linear_out"}


# --------------------------------------------------------------------------------------------------
# FP8 primitive
# --------------------------------------------------------------------------------------------------


@torch.library.custom_op("flux2q::fp8_mm", mutates_args=())
def fp8_mm(
    a_q: torch.Tensor, a_g: torch.Tensor, w_q: torch.Tensor, w_g: torch.Tensor
) -> torch.Tensor:
    return torch._scaled_mm(a_q, w_q.t(), scale_a=a_g, scale_b=w_g, out_dtype=torch.bfloat16)


@fp8_mm.register_fake
def _fp8_mm_fake(a_q, a_g, w_q, w_g):
    return a_q.new_empty((a_q.shape[0], w_q.shape[0]), dtype=torch.bfloat16)


# --------------------------------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------------------------------


class QuantLinear(nn.Module):
    """Bias-free linear layer holding the official FP8 weight; activations quantized live."""

    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn)
        )
        self.register_buffer("weight_scale", torch.empty((), dtype=torch.float32))  # decode scale
        self.register_buffer("input_scale", torch.empty((), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        # comfy_kitchen quantize_per_tensor_fp8
        scaled = x2 * (1.0 / self.input_scale).to(x2.dtype)
        a_q = scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        out = fp8_mm(a_q, self.input_scale, self.weight, self.weight_scale)
        return out.reshape(*lead, self.out_features).to(x.dtype)

    def extra_repr(self) -> str:
        return f"fp8, in={self.in_features}, out={self.out_features}"


def diffusers_name(layer: str) -> str:
    """BFL layer name -> diffusers module path."""
    match = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_(attn|mlp)\.(\w+)", layer)
    if match:
        index, stream, kind, leaf = match.groups()
        base = f"transformer_blocks.{index}"
        if kind == "attn":
            return f"{base}.{_DOUBLE_ATTENTION[(stream, leaf)]}"
        feed_forward = "ff" if stream == "img" else "ff_context"
        return f"{base}.{feed_forward}.{_DOUBLE_MLP[leaf]}"
    match = re.fullmatch(r"single_blocks\.(\d+)\.(linear1|linear2)", layer)
    if match:
        index, leaf = match.groups()
        target = "to_qkv_mlp_proj" if leaf == "linear1" else "to_out"
        return f"single_transformer_blocks.{index}.attn.{target}"
    raise KeyError(layer)


def _get_module(root: nn.Module, path: str) -> nn.Module:
    module = root
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set_module(root: nn.Module, path: str, new: nn.Module) -> None:
    *parents, leaf = path.split(".")
    parent = _get_module(root, ".".join(parents))
    if leaf.isdigit():
        parent[int(leaf)] = new
    else:
        setattr(parent, leaf, new)


def load_quantized_transformer(
    single_file: Path | str, transformer_directory: Path | str, device: str = "cuda"
) -> nn.Module:
    """Build the transformer from the official FP8 single file.

    The quantized linears become ``QuantLinear`` modules; the plain bf16 tensors go through
    diffusers' own BFL -> diffusers converter. The architecture comes from the snapshot's
    ``transformer/config.json``.
    """
    from diffusers import Flux2Transformer2DModel
    from diffusers.loaders.single_file_utils import (
        convert_flux2_transformer_checkpoint_to_diffusers,
    )

    config = Flux2Transformer2DModel.load_config(str(transformer_directory))
    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_config(config).to(torch.bfloat16)
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(single_file), "pt", device=device) as handle:
        layers = sorted(json.loads(handle.metadata()["_quantization_metadata"])["layers"].items())
        formats = {value["format"] for _, value in layers}
        if formats != {"float8_e4m3fn"}:
            raise ValueError(f"{single_file} is not an FP8 transformer (layer formats {formats})")
        suffixes = (".weight", ".weight_scale", ".input_scale")
        quantized = {f"{layer}{suffix}" for layer, _ in layers for suffix in suffixes}
        for layer, _ in layers:
            target = diffusers_name(layer)
            weight = handle.get_tensor(f"{layer}.weight")
            with torch.device("meta"):
                _set_module(model, target, QuantLinear(weight.shape[0], weight.shape[1]))
            state[f"{target}.weight"] = weight
            state[f"{target}.weight_scale"] = handle.get_tensor(f"{layer}.weight_scale")
            state[f"{target}.input_scale"] = handle.get_tensor(f"{layer}.input_scale")
            _drop_unfused_projections(model, target)
        # safe_open handles expose keys() but are not iterable themselves.
        plain = {key: handle.get_tensor(key) for key in handle.keys() if key not in quantized}  # noqa: SIM118
    state.update(convert_flux2_transformer_checkpoint_to_diffusers(plain))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    leftover = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if tensor.is_meta
    ]
    if missing or unexpected or leftover:
        raise ValueError(
            f"{single_file} does not fill the transformer: missing {missing[:5]}, unexpected "
            f"{unexpected[:5]}, still empty {leftover[:5]}"
        )
    _require_fused_projections(model, single_file)
    model.to(device)
    model.requires_grad_(False).eval()
    return model


def _require_fused_projections(model: nn.Module, single_file: Path | str) -> None:
    """Refuse a file whose image q, k, v stay separate bf16 next to the fused FP8 text qkv.

    The pinned 4B file quantizes the fused qkv of both streams; diffusers' Flux2 attention reads
    either all fused or all separate projections, so any other layout cannot run.
    """
    for name, module in model.named_modules():
        if hasattr(module, "to_added_qkv") and hasattr(module, "to_q"):
            raise ValueError(
                f"{single_file} leaves the image q, k, v of {name} unquantized; this loader "
                "supports the FLUX.2-klein-4B FP8 layout only (fused FP8 qkv in both streams)"
            )


def _drop_unfused_projections(model: nn.Module, target: str) -> None:
    """The official files fuse q, k and v; the separate projections are removed."""
    if target.endswith(".attn.to_qkv"):
        attention = _get_module(model, target.rsplit(".", 1)[0])
        attention.fused_projections = True
        for dead in ("to_q", "to_k", "to_v"):
            delattr(attention, dead)
    elif target.endswith(".attn.to_added_qkv"):
        attention = _get_module(model, target.rsplit(".", 1)[0])
        for dead in ("add_q_proj", "add_k_proj", "add_v_proj"):
            delattr(attention, dead)
