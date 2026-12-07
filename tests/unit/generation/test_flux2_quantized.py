"""CPU checks of the ported FLUX.2 FP8 transformer helpers (no kernel, no model)."""

from __future__ import annotations

import pytest
import torch

from caption_curation.generation import flux2_quantized as quantized


@pytest.mark.parametrize(
    "layer, target",
    [
        ("double_blocks.0.img_attn.qkv", "transformer_blocks.0.attn.to_qkv"),
        ("double_blocks.4.txt_attn.qkv", "transformer_blocks.4.attn.to_added_qkv"),
        ("double_blocks.1.img_attn.proj", "transformer_blocks.1.attn.to_out.0"),
        ("double_blocks.2.txt_attn.proj", "transformer_blocks.2.attn.to_add_out"),
        ("double_blocks.3.img_mlp.0", "transformer_blocks.3.ff.linear_in"),
        ("double_blocks.3.txt_mlp.2", "transformer_blocks.3.ff_context.linear_out"),
        ("single_blocks.7.linear1", "single_transformer_blocks.7.attn.to_qkv_mlp_proj"),
        ("single_blocks.7.linear2", "single_transformer_blocks.7.attn.to_out"),
    ],
)
def test_bfl_names_map_to_diffusers(layer: str, target: str) -> None:
    assert quantized.diffusers_name(layer) == target


def test_unknown_layer_is_refused() -> None:
    with pytest.raises(KeyError):
        quantized.diffusers_name("final_layer.linear")


def test_fp8_linear_quantizes_activations_with_the_static_scale() -> None:
    layer = quantized.QuantLinear(out_features=3, in_features=4)
    assert layer.weight.dtype == torch.float8_e4m3fn and layer.weight.shape == (3, 4)
    assert {name for name, _ in layer.named_buffers()} == {"weight", "weight_scale", "input_scale"}
    assert "fp8, in=4, out=3" in repr(layer)


def test_a_file_with_unquantized_image_projections_is_refused() -> None:
    from torch import nn

    attention = nn.Module()
    attention.to_added_qkv = nn.Linear(4, 12, bias=False)
    attention.to_q = nn.Linear(4, 4, bias=False)
    root = nn.Module()
    root.block = attention
    with pytest.raises(ValueError, match=r"FLUX\.2-klein-4B FP8 layout only"):
        quantized._require_fused_projections(root, "other.safetensors")
    del attention.to_q
    quantized._require_fused_projections(root, "other.safetensors")
