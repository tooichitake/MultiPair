"""Official fused-QKV OpenAI CLIP vision behind a small Hugging Face output adapter.

The numerical backend is the frozen OpenAI implementation (commit d05afc43); Hugging Face only loads
the identical pinned checkpoint and keeps supplying the text model. Raw pre-``ln_post`` tokens are
exposed for PCM-Net.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .._vendor.openai_clip.vision import VisionTransformer

if TYPE_CHECKING:
    from transformers import CLIPVisionConfig
    from transformers.modeling_outputs import BaseModelOutputWithPooling

_RENAMES = (
    ("embeddings.patch_embedding.", "conv1."),
    ("pre_layrnorm.", "ln_pre."),
    ("post_layernorm.", "ln_post."),
)
_LAYER_RENAMES = (
    ("self_attn.out_proj", "attn.out_proj"),
    ("layer_norm1", "ln_1"),
    ("layer_norm2", "ln_2"),
    ("mlp.fc1", "mlp.c_fc"),
    ("mlp.fc2", "mlp.c_proj"),
)


def official_visual_state(hugging_face_vision: nn.Module, projection: nn.Module) -> dict:
    """Map every checkpoint tensor explicitly onto the OpenAI layout; precision is unchanged."""
    source = hugging_face_vision.state_dict()
    state = {}
    for key, value in source.items():
        if key == "embeddings.class_embedding":
            state["class_embedding"] = value
        elif key == "embeddings.position_embedding.weight":
            state["positional_embedding"] = value
        else:
            for old, new in _RENAMES:
                if key.startswith(old):
                    state[key.replace(old, new)] = value
    for layer in range(hugging_face_vision.config.num_hidden_layers):
        old, new = f"encoder.layers.{layer}.", f"transformer.resblocks.{layer}."
        for suffix in ("weight", "bias"):
            state[f"{new}attn.in_proj_{suffix}"] = torch.cat(
                [source[f"{old}self_attn.{part}_proj.{suffix}"] for part in ("q", "k", "v")], dim=0
            )
            for previous, current in _LAYER_RENAMES:
                state[f"{new}{current}.{suffix}"] = source[f"{old}{previous}.{suffix}"]
    state["proj"] = projection.weight.T
    return state


class OfficialVisualProjection(nn.Module):
    """The original ``x @ proj`` layout instead of a transposed Linear."""

    def __init__(self, projection: torch.Tensor) -> None:
        super().__init__()
        self.projection = projection

    @property
    def weight(self) -> torch.Tensor:
        return self.projection.T

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.projection


class OfficialCLIPVisionAdapter(nn.Module):
    """Raw tokens and the ``ln_post`` CLS through the Hugging Face output type."""

    def __init__(self, visual: VisionTransformer, config: CLIPVisionConfig) -> None:
        super().__init__()
        self.official_visual = visual
        self.config = config

    @property
    def post_layernorm(self) -> nn.Module:
        return self.official_visual.ln_post

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> BaseModelOutputWithPooling:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        if kwargs:
            raise TypeError("The official CLIP vision adapter accepts pixel_values only")
        visual = self.official_visual
        # The original VisionTransformer.forward operators up to the projection.
        x = visual.conv1(pixel_values)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x).permute(1, 0, 2)
        x = visual.transformer(x).permute(1, 0, 2)
        return BaseModelOutputWithPooling(
            last_hidden_state=x, pooler_output=visual.ln_post(x[:, 0, :])
        )


def use_official_clip_vision(model: nn.Module) -> nn.Module:
    """Replace only the vision operators of a pinned OpenAI ViT-B/32 CLIPModel."""
    config = model.config.vision_config
    if (
        config.hidden_act,
        config.hidden_size,
        config.patch_size,
        config.image_size,
        config.num_hidden_layers,
        config.num_attention_heads,
    ) != ("quick_gelu", 768, 32, 224, 12, 12):
        raise ValueError("The official adapter requires OpenAI CLIP ViT-B/32")
    visual = VisionTransformer(
        config.image_size,
        config.patch_size,
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        model.config.projection_dim,
    )
    visual.load_state_dict(
        official_visual_state(model.vision_model, model.visual_projection), strict=True
    )
    model.vision_model = OfficialCLIPVisionAdapter(visual, config)
    model.visual_projection = OfficialVisualProjection(visual.proj)
    return model
