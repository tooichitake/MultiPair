"""PCM-Net: a visual concept encoder and a transformer caption decoder over CLIP ViT-B/32 features.

Written after PCM-Net (Luo et al., github.com/jianjieluo/PCM-Net at commit 5e0c8dbe, built on
X-modaler by Li et al. and the BERT layers of Hugging Face Transformers, Apache-2.0), and equal to
that code bit for bit: the parameter names (so every earlier checkpoint loads), the order of
parameter construction and of the dropout draws (the random streams), and the in-place
normalizations noted below all follow it. Tests pin this against numbers recorded from the upstream
code; change the order of an operation only together with them.

Inputs: the CLIP patch tokens before ``ln_post`` [B, 49, 768], the projected global feature
[B, 512] and token ids [B, L]. The image's top-matching patches take a concept embedding in
training; at inference the concept tokens are appended behind the 49 patch tokens instead.

Around the model: ``loss`` (the training loss), ``decoding`` (beam search), ``data.vocabulary`` (the
word list) and ``models.checkpoint`` (building a model and restoring it from a checkpoint).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor, nn

from .loss import caption_loss

PCMNET_COMMIT = "5e0c8dbeabba8a407d7a8046bc8774dea9b07432"  # the code this model reproduces
MASKED = -10000.0  # added to the attention scores of a masked position
TAG_TEMPERATURE = 0.01
NORM_EPSILON = 1e-12  # of the transformer layers' LayerNorm


@dataclass(frozen=True)
class PcmnetModelConfig:
    """The official COCO ViT-B/32 dimensions and dropout rates; the loss constants."""

    vocab_size: int = 10200
    hidden_size: int = 512
    encoder_layers: int = 3
    decoder_layers: int = 3
    attention_heads: int = 8
    intermediate_size: int = 2048
    position_max_len: int = 5000
    patch_count: int = 49
    tag_topk: int = 5
    patch_tag_topk: float = 5.0
    tag_threshold: float = 0.0
    visual_dropout: float = 0.5
    token_dropout: float = 0.1
    predictor_dropout: float = 0.5
    hidden_dropout: float = 0.2
    attention_dropout: float = 0.3
    intermediate_dropout: float = 0.2
    ffn_dropout: float = 0.2
    noise_variance: float = 0.016
    label_smoothing: float = 0.1
    loss_alpha: float = 2.5
    focal_gamma: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must lie in [0, 1), got {self.label_smoothing}")

    @classmethod
    def from_checkpoint(cls, stored: Mapping) -> PcmnetModelConfig:
        """The model settings of a checkpoint's config."""
        return cls(**stored)


# --------------------------------------------------------------------------------------------------
# Transformer layers
# --------------------------------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention: query [B, Q, D], key and value [B, K, D]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.heads = config.attention_heads
        self.head_size = config.hidden_size // config.attention_heads
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.attention_dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        """[B, L, D] -> [B, heads, L, head_size]."""
        return x.view(*x.shape[:-1], self.heads, self.head_size).permute(0, 2, 1, 3)

    def memory(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """The projected keys and values [B, heads, K, head_size] of [B, K, D]."""
        return self._split_heads(self.key(key)), self._split_heads(self.value(value))

    def _attend(self, q: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None) -> Tensor:
        scores = torch.matmul(q, keys.transpose(-1, -2)) / math.sqrt(self.head_size)
        if mask is not None:
            scores = scores + mask
        weights = self.dropout(F.softmax(scores, dim=-1))
        attended = torch.matmul(weights, values).permute(0, 2, 1, 3).contiguous()
        return attended.view(*attended.shape[:-2], self.heads * self.head_size)

    def attend(self, query: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None) -> Tensor:
        """query [B, Q, D] over projected keys and values; mask added to the scores -> [B, Q, D]."""
        return self._attend(self._split_heads(self.query(query)), keys, values, mask)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        # Query first: with keys and values first the recorded golden steps differ in their last
        # bits from step 13 on, although the arithmetic is the same.
        q = self._split_heads(self.query(query))
        return self._attend(q, *self.memory(key, value), mask)


class AddNorm(nn.Module):
    """A projection with dropout, added to the input and normalized."""

    def __init__(self, in_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.dense = nn.Linear(in_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=NORM_EPSILON)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        return self.LayerNorm(self.dropout(self.dense(x)) + residual)


class AttentionBlock(nn.Module):
    """Multi-head attention and ``AddNorm`` with the query as residual; [B, Q, D] -> [B, Q, D].

    Attribute names (``self``, ``output``) are those of the upstream checkpoint keys."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.self = MultiHeadAttention(config)
        self.output = AddNorm(config.hidden_size, config.hidden_size, config.hidden_dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        return self.output(self.self(query, key, value, mask), query)


class Intermediate(nn.Module):
    """Feed-forward expansion D -> intermediate_size (ReLU, dropout); [B, L, D] -> [B, L, I]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dropout = nn.Dropout(config.intermediate_dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(F.relu(self.dense(x)))


class LayerMemory(NamedTuple):
    """Projected keys and values [N, heads, K, head_size] a decoder layer keeps while decoding."""

    keys: Tensor
    values: Tensor


class EncoderLayer(nn.Module):
    """One visual encoder layer: self-attention, then the feed-forward block; [B, L, D]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.attention = AttentionBlock(config)
        self.intermediate = Intermediate(config)
        self.output = AddNorm(config.intermediate_size, config.hidden_size, config.ffn_dropout)

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        attended = self.attention(x, x, x, mask)
        return self.output(self.intermediate(attended), attended)


class DecoderLayer(nn.Module):
    """One caption decoder layer: self-attention over the tokens, attention over the visual tokens
    (``x_att``, the upstream name) and the feed-forward block; [B, L, D] -> [B, L, D]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.self_attn = AttentionBlock(config)
        self.x_att = AttentionBlock(config)
        self.intermediate = Intermediate(config)
        self.output = AddNorm(config.intermediate_size, config.hidden_size, config.ffn_dropout)

    def forward(
        self, tokens: Tensor, visual: Tensor, token_mask: Tensor | None, visual_mask: Tensor | None
    ) -> Tensor:
        x = self.self_attn(tokens, tokens, tokens, token_mask)
        x = self.x_att(x, visual, visual, visual_mask)
        return self.output(self.intermediate(x), x)

    def step(
        self, token: Tensor, past: LayerMemory, visual: LayerMemory, visual_mask: Tensor | None
    ) -> tuple[Tensor, LayerMemory]:
        """One decoding step: token [N, 1, D], the projected keys and values of the earlier steps
        and of the visual tokens. Returns [N, 1, D] and the extended ``past``."""
        attention = self.self_attn.self
        new_keys, new_values = attention.memory(token, token)
        past = LayerMemory(
            torch.cat([past.keys, new_keys], dim=2), torch.cat([past.values, new_values], dim=2)
        )
        x = self.self_attn.output(attention.attend(token, past.keys, past.values, None), token)
        attended = self.x_att.self.attend(x, visual.keys, visual.values, visual_mask)
        x = self.x_att.output(attended, x)
        return self.output(self.intermediate(x), x), past


class Encoder(nn.Module):
    """Self-attention over the visual tokens; the first token becomes a summary of all layers."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.encoder_layers)])
        self.gvfeat_embed = nn.Sequential(
            nn.Linear(config.hidden_size * (config.encoder_layers + 1), config.hidden_size),
            nn.LayerNorm(config.hidden_size),
        )

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        """x [B, V, D] -> [B, V, D]."""
        summaries = [x[:, 0]]
        for layer in self.layers:
            x = layer(x, mask)
            summaries.append(x[:, 0])
        summary = self.gvfeat_embed(torch.cat(summaries, dim=-1))
        return torch.cat([summary.unsqueeze(1), x[:, 1:]], dim=1)


class Decoder(nn.Module):
    """The stack of decoder layers (``g_layers``, the upstream name); [B, L, D] -> [B, L, D]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.g_layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.decoder_layers)])

    def forward(
        self, tokens: Tensor, visual: Tensor, token_mask: Tensor | None, visual_mask: Tensor | None
    ) -> Tensor:
        """tokens [B, L, D] -> [B, L, D]."""
        for layer in self.g_layers:
            tokens = layer(tokens, visual, token_mask, visual_mask)
        return tokens


# --------------------------------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------------------------------


class SinusoidalPositions(nn.Module):
    """Sinusoidal position table [1, max_len, D] kept as the buffer ``pe``."""

    def __init__(self, dim: int, max_len: int) -> None:
        super().__init__()
        table = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        scale = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(max_len * 2.0) / dim))
        table[:, 0::2] = torch.sin(position * scale)
        table[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", table.unsqueeze(0))


class TokenEmbedding(nn.Module):
    """Word embedding plus position encoding, normalized, with dropout; ids [B, L] -> [B, L, D]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embeddings_norm = nn.LayerNorm(config.hidden_size)
        self.embeddings_dropout = nn.Dropout(config.token_dropout)
        self.embeddings_pos = SinusoidalPositions(config.hidden_size, config.position_max_len)

    def _finish(self, x: Tensor) -> Tensor:
        return self.embeddings_dropout(self.embeddings_norm(x))

    def forward(self, ids: Tensor) -> Tensor:
        """ids [B, L] -> [B, L, D]."""
        return self._finish(self.embeddings(ids) + self.embeddings_pos.pe[:, : ids.shape[1]])

    def step(self, ids: Tensor, position: int) -> Tensor:
        """ids [B] of one decoding step -> [B, 1, D]."""
        return self._finish(self.embeddings(ids) + self.embeddings_pos.pe[:, position]).unsqueeze(1)


def _unit_length_(x: Tensor, epsilon: float = 0.0) -> Tensor:
    """Normalize the last dimension in place. The in-place updates of the tag buffer and of the
    global feature are part of the recorded arithmetic: repeating them changes the last bits."""
    x /= x.norm(dim=-1, keepdim=True) + epsilon
    return x


class VisualEmbedding(nn.Module):
    """Patch and global tokens with visual-aware concept tokens from the frozen CLIP head.

    Both branches find, for every image, the concepts closest to its global feature and the patches
    closest to those concepts. ``forward`` returns [B, 50, D] and no mask in training (the selected
    patches are replaced) and [B, 99, D] with a mask at inference (concept tokens appended, those of
    the unselected patches masked).
    """

    def __init__(
        self,
        config: PcmnetModelConfig,
        tag_embeddings: Tensor,
        clip_ln_weight: np.ndarray,
        clip_ln_bias: np.ndarray,
        clip_projection: np.ndarray,
    ) -> None:
        super().__init__()
        size = config.hidden_size
        self.tag_topk = config.tag_topk
        self.tag_threshold = config.tag_threshold
        self.patch_tag_topk = int(config.patch_tag_topk)
        self.noise_variance = config.noise_variance
        clip_head = nn.LayerNorm(768, eps=1e-5)
        with torch.no_grad():
            clip_head.weight.copy_(torch.as_tensor(clip_ln_weight))
            clip_head.bias.copy_(torch.as_tensor(clip_ln_bias))
        # Drawn before the linear layers: this order is the random stream of a fresh fit.
        positions = nn.Parameter(torch.zeros(1, config.patch_count + 1, size))
        nn.init.trunc_normal_(positions, std=0.02, a=-2, b=2)
        token_type = nn.Embedding(2, size)
        self.embeddings = nn.Linear(768, size)
        self.g_embeddings = nn.Linear(512, size)
        self.embeddings_norm = nn.LayerNorm(size)
        self.embeddings_dropout = nn.Dropout(config.visual_dropout)
        self.embeddings_pos = positions
        self.t_embeddings = nn.Linear(512, size)
        # Not persistent (a checkpoint stores it apart) and changed in place during training.
        self.register_buffer("tag_vocab_embed", tag_embeddings, persistent=False)
        self.embeddings_token_type = token_type
        self.ln_post = clip_head.requires_grad_(False)
        self.proj = nn.Parameter(
            torch.as_tensor(clip_projection, dtype=torch.float32).detach().clone(),
            requires_grad=False,
        )

    @torch.no_grad()
    def _concept_tokens(self, patches: Tensor, global_features: Tensor) -> tuple[Tensor, Tensor]:
        """Per patch its concept mixture [B, 49, 512], and which patches take it [B, 49, 1]."""
        # FP32 under autocast: the top-k concepts and the replaced patches are discrete choices.
        with torch.autocast("cuda", enabled=False):
            return self._concept_tokens_fp32(patches, global_features)

    def _concept_tokens_fp32(
        self, patches: Tensor, global_features: Tensor
    ) -> tuple[Tensor, Tensor]:
        images = _unit_length_(global_features)
        tags = _unit_length_(self.tag_vocab_embed)
        similarity = torch.matmul(images, tags.transpose(1, 0)) / TAG_TEMPERATURE
        top_probabilities, top_tags = torch.topk(F.softmax(similarity, dim=-1), k=self.tag_topk)
        tag_mask = (top_probabilities > self.tag_threshold).float()  # [B, topk]
        chosen = self.tag_vocab_embed[top_tags] * tag_mask.unsqueeze(-1)  # [B, topk, 512]
        local = self.ln_post(patches) @ self.proj  # [B, 49, 512]
        _unit_length_(local, epsilon=1e-9)
        _unit_length_(chosen, epsilon=1e-9)
        patch_similarity = torch.einsum("bid,btd->bit", local, chosen)  # [B, 49, topk]
        weights = F.softmax(patch_similarity / TAG_TEMPERATURE, dim=-1)
        mixture = (weights.unsqueeze(-1) * chosen.unsqueeze(1)).sum(-2)
        batch, patch_count, tag_count = patch_similarity.shape
        masked = (patch_similarity * tag_mask.unsqueeze(1)).view(batch, -1)
        pair_weights = F.softmax(masked / TAG_TEMPERATURE, dim=-1)
        _, top_pairs = torch.topk(pair_weights, k=self.patch_tag_topk, dim=-1)
        selected = torch.scatter(
            pair_weights.new_zeros(batch, patch_count * tag_count), -1, top_pairs, value=1
        )
        replace = (selected.view(batch, patch_count, tag_count).sum(-1) > 0).unsqueeze(-1).float()
        return mixture, replace

    def _perturbed(self, global_features: Tensor) -> Tensor:
        x = F.normalize(global_features, dim=-1)
        x = x + torch.randn(x.shape, device=x.device) * math.sqrt(self.noise_variance)
        return F.normalize(x, dim=-1)

    def forward(self, patches: Tensor, global_features: Tensor) -> tuple[Tensor, Tensor | None]:
        mixture, replace = self._concept_tokens(patches, global_features)
        tokens = self.embeddings(patches)
        concepts = self.t_embeddings(mixture)
        if self.training:
            tokens = tokens * (1 - replace) + concepts * replace
            if self.noise_variance > 0:
                global_features = self._perturbed(global_features)
            positions, mask = self.embeddings_pos, None
            leading = 1
        else:
            tokens = torch.cat([tokens, concepts], dim=-2)
            positions = torch.cat([self.embeddings_pos, self.embeddings_pos[:, 1:]], dim=-2)
            leading = self.embeddings_pos.shape[1]
            keep = torch.cat([replace.new_ones(len(replace), leading), replace.squeeze(-1)], dim=-1)
            mask = (1.0 - keep)[:, None, None, :] * MASKED
        summary = self.g_embeddings(global_features).view(len(tokens), -1, tokens.shape[-1])
        tokens = torch.cat([summary, tokens], dim=1) + positions
        replaced = replace.squeeze(-1).long()
        token_types = torch.cat([replaced.new_zeros(len(replaced), leading), replaced], dim=-1)
        tokens = F.relu(tokens + self.embeddings_token_type(token_types))
        return self.embeddings_dropout(self.embeddings_norm(tokens)), mask


class Predictor(nn.Module):
    """Dropout and the vocabulary projection; hidden [B, L, D] -> logits [B, L, vocabulary]."""

    def __init__(self, config: PcmnetModelConfig) -> None:
        super().__init__()
        self.logits = nn.Linear(config.hidden_size, config.vocab_size)
        self.dropout = nn.Dropout(config.predictor_dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.logits(self.dropout(hidden))


# --------------------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------------------


class PCMNet(nn.Module):
    """The PCM-Net captioner: concept-guided visual encoder, caption decoder and word predictor.

    ``forward`` returns the logits [B, L, vocabulary] of a teacher-forced batch, ``forward_loss``
    the weighted training loss (``models.loss``); decoding is ``models.decoding.beam_search``."""

    def __init__(
        self,
        config: PcmnetModelConfig,
        *,
        tag_embeddings: Tensor,
        clip_ln_weight: np.ndarray,
        clip_ln_bias: np.ndarray,
        clip_projection: np.ndarray,
    ) -> None:
        super().__init__()
        self.config = config
        if config.hidden_size % config.attention_heads or config.patch_count != 49:
            raise ValueError("ViT-B/32 PCM-Net needs 49 patches and divisible attention dimensions")
        # A private copy: the buffer changes during training and the caller reuses its tensor.
        tags = torch.as_tensor(tag_embeddings, dtype=torch.float32).detach().clone()
        if tags.ndim != 2 or tags.shape[1] != 512 or tags.shape[0] < config.tag_topk:
            raise ValueError("Expected at least tag_topk 512-dimensional concept embeddings")
        if np.shape(clip_projection) != (768, 512):
            raise ValueError(
                "The CLIP projection must be [768, 512] (the transposed HF linear weight)"
            )
        self.visual_embed = VisualEmbedding(
            config, tags, clip_ln_weight, clip_ln_bias, clip_projection
        )
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.token_embed = TokenEmbedding(config)
        self.predictor = Predictor(config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode_visual(
        self, patches: Tensor, global_features: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        """patches [B, 49, 768], global_features [B, 512] -> tokens [B, V, D] and their mask."""
        if patches.shape[1:] != (49, 768) or global_features.shape != (len(patches), 512):
            raise ValueError("Expected image_patches [B, 49, 768] and image_global [B, 512]")
        tokens, mask = self.visual_embed(patches, F.normalize(global_features, dim=-1))
        return self.encoder(tokens, mask), mask

    def forward(self, image_patches: Tensor, image_global: Tensor, input_ids: Tensor) -> Tensor:
        """Teacher-forced logits [B, L, vocabulary] of the token ids [B, L]."""
        visual, visual_mask = self.encode_visual(image_patches, image_global)
        length = input_ids.shape[1]
        allowed = torch.tril(torch.ones(length, length, device=input_ids.device))
        causal = (1 - allowed)[None, None] * MASKED
        hidden = self.decoder(self.token_embed(input_ids), visual, causal, visual_mask)
        return self.predictor(hidden)

    def forward_loss(self, batch: Mapping[str, Tensor]) -> Tensor:
        logits = self(batch["image_patches"], batch["image_global"], batch["input_ids"])
        if batch["loss_weights"].shape != (logits.shape[0],):
            raise ValueError("loss_weights must hold one score per caption")
        # The loss is FP32 whatever autocast the caller runs under (the logits of a reduced
        # precision head are upcast, not recomputed).
        with torch.autocast("cuda", enabled=False):
            return caption_loss(
                logits.float(), batch["target_ids"], batch["loss_weights"], self.config
            )
