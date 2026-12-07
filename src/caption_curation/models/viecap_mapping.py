"""The mapping network of ViECap (``ClipCap.py::MappingNetwork`` of the release).

A CLIP vector [B, 512] is spread over ``prefix_tokens`` tokens by one linear layer; as many
learnable constant tokens are appended; the ``2 * prefix_tokens`` tokens run through
``projector_layers`` pre-LayerNorm transformer layers; the outputs at the constant tokens are the
soft prompt [B, prefix_tokens, width]. A layer is ``x = x + attention(norm1(x)); x = x +
mlp(norm2(x))``, with ``projector_heads`` heads of width / heads, queries and keys-and-values
without bias and the output projection with bias, a feed-forward ReLU network of ``width *
projector_mlp_ratio`` hidden units, no dropout, no mask, no positional embedding and no final
LayerNorm. Initialisation is PyTorch's default for the layers and a standard normal for the
constants; the module names are the release's, so that its mapping-network weights load into this
module unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor, nn

from ..config.viecap import ViecapModelConfig


class MappingAttention(nn.Module):
    """Multi-head self-attention without bias on the queries and the keys and values."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.to_queries = nn.Linear(width, width, bias=False)
        self.to_keys_values = nn.Linear(width, 2 * width, bias=False)
        self.project = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, width = x.shape  # [B, N, D]
        queries = self.to_queries(x).view(batch, tokens, self.heads, -1).transpose(1, 2)
        keys, values = self.to_keys_values(x).view(batch, tokens, 2, self.heads, -1).unbind(2)
        attended = F.scaled_dot_product_attention(
            queries, keys.transpose(1, 2), values.transpose(1, 2), scale=self.scale
        )  # [B, heads, N, D / heads]
        return self.project(attended.transpose(1, 2).reshape(batch, tokens, width))


class MappingMlp(nn.Module):
    """The feed-forward network of a layer: width -> hidden -> width, ReLU in between."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class MappingLayer(nn.Module):
    """One pre-LayerNorm transformer layer."""

    def __init__(self, width: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = MappingAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = MappingMlp(width, hidden)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MappingTransformer(nn.Module):
    """The stack of layers (a module of its own so that the parameter names are the release's)."""

    def __init__(self, width: int, heads: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(*(MappingLayer(width, heads, hidden) for _ in range(layers)))

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class MappingNetwork(nn.Module):
    """CLIP vector [B, clip_dim] -> soft prompt [B, prefix_tokens, width]."""

    def __init__(self, config: ViecapModelConfig) -> None:
        super().__init__()
        self.prefix_tokens = config.prefix_tokens
        self.linear = nn.Linear(config.clip_dim, config.prefix_tokens * config.width)
        self.prefix_const = nn.Parameter(torch.randn(config.prefix_tokens, config.width))
        self.transformer = MappingTransformer(
            config.width,
            config.projector_heads,
            config.projector_mlp_ratio * config.width,
            config.projector_layers,
        )

    def forward(self, image_global: Tensor) -> Tensor:
        batch = image_global.shape[0]
        tokens = self.linear(image_global).view(batch, self.prefix_tokens, -1)  # [B, L, width]
        constants = self.prefix_const.expand(batch, -1, -1)  # [B, L, width]
        return self.transformer(torch.cat([tokens, constants], dim=1))[:, self.prefix_tokens :]
