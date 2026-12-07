"""The ViECap captioner (SYN-ViECap when it trains on synthetic pictures).

A frozen CLIP image vector (the projected ViT-B/32 global embedding, computed outside this model)
goes through the mapping network of the release (``models.viecap_mapping``), which writes
``prefix_tokens`` soft-prompt vectors; a hard prompt, "There are e1, e2 in image.", holds the
entities (the filtered nouns of the caption in training, the entities retrieved by CLIP in
decoding); a fully fine-tuned GPT-2 reads [soft prompt; hard prompt] and writes the caption. The
loss is the mean negative log-likelihood over the caption tokens of the batch; the soft and hard
prompt positions are inputs only.

Training and decoding agree on the layout: the positions of the real tokens are 0, 1, 2, ... in
every row (``forward`` packs a row as soft prompt, prompt, caption, then padding; the decoding
packs the prefix with left padding, see ``models.viecap_decoding``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor, nn
from transformers import GPT2Config, GPT2LMHeadModel

from ..config.viecap import ViecapModelConfig
from .viecap_mapping import MappingNetwork


def gpt2_config(config: ViecapModelConfig) -> GPT2Config:
    """The GPT-2 architecture of a model configuration (the defaults are GPT-2 base)."""
    return GPT2Config(
        vocab_size=config.vocab_size,
        n_positions=config.context_length,
        n_embd=config.width,
        n_layer=config.depth,
        n_head=config.heads,
        embd_pdrop=config.dropout,
        resid_pdrop=config.dropout,
        attn_pdrop=config.dropout,
    )


def _parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


class ViecapModel(nn.Module):
    """Mapping network + GPT-2: ``forward_loss`` trains it and ``soft_prompt`` with
    ``language_model`` is what the decode of ``training.viecap_decoder`` searches with."""

    def __init__(
        self, config: ViecapModelConfig, language_model: GPT2LMHeadModel | None = None
    ) -> None:
        super().__init__()
        self.config = config
        self.projector = MappingNetwork(config)
        # A random GPT-2 of the right architecture when none is given: a checkpoint overwrites it.
        if language_model is None:
            language_model = GPT2LMHeadModel(gpt2_config(config))
        self.language_model = language_model
        reading = self.language_model.config
        if (reading.n_embd, reading.n_layer, reading.vocab_size) != (
            config.width,
            config.depth,
            config.vocab_size,
        ):
            raise ValueError("The language model does not have the architecture of the config")

    @classmethod
    def pretrained(cls, config: ViecapModelConfig, snapshot: Path) -> ViecapModel:
        """The model with the GPT-2 weights of the local snapshot directory (offline) and a freshly
        initialised mapping network."""
        language_model = GPT2LMHeadModel.from_pretrained(
            str(snapshot), config=gpt2_config(config), local_files_only=True, dtype=torch.float32
        )
        return cls(config, language_model)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def parameter_counts(self) -> dict[str, int]:
        """Trainable parameters of the mapping network, of GPT-2 (tied embeddings counted once)
        and of the whole model."""
        return {
            "projector": _parameter_count(self.projector),
            "language_model": _parameter_count(self.language_model),
            "total": _parameter_count(self),
        }

    def soft_prompt(self, image_global: Tensor) -> Tensor:
        """image_global [B, 512] (any scale) -> soft prompt [B, L, width]; the vector is
        L2-normalised here, so training and decoding see the same input."""
        return self.projector(F.normalize(image_global.float(), dim=-1))

    def forward(
        self,
        image_global: Tensor,
        prompt_ids: Tensor,
        prompt_mask: Tensor,
        caption_ids: Tensor,
        caption_mask: Tensor,
    ) -> Tensor:
        """The negative log-likelihood of every caption token [B, C], zero at padding.

        prompt_ids [B, P] and caption_ids [B, C] are right padded (the masks, [B, P] and [B, C],
        are true on the real prefix of the row); a row is packed as soft prompt, prompt, caption
        and the caption tokens are predicted from the position before them.
        """
        batch, caption_width = caption_ids.shape
        wte = self.language_model.transformer.wte
        soft = self.soft_prompt(image_global)  # [B, L, width]
        prompt = wte(prompt_ids.long().clamp(min=0))  # [B, P, width]
        caption = wte(caption_ids.long().clamp(min=0))  # [B, C, width]
        source = torch.cat([soft.to(prompt.dtype), prompt, caption], dim=1)  # [B, L + P + C, width]
        total, width = source.shape[1], source.shape[2]
        prompt_length = prompt_mask.bool().sum(dim=1)  # [B]
        caption_start = self.config.prefix_tokens + prompt_length  # [B] first caption column
        columns = torch.arange(total, device=source.device)[None]  # [1, T]
        # Column j of a row reads the source column j up to the prompt and, after it, the caption
        # block, which starts at L + P in the source: the padding of the prompt is skipped.
        shift = prompt_ids.shape[1] - prompt_length  # [B]
        index = torch.where(columns < caption_start[:, None], columns, columns + shift[:, None])
        packed = source.gather(1, index.clamp(max=total - 1)[..., None].expand(-1, -1, width))
        hidden = self.language_model.transformer(
            inputs_embeds=packed, use_cache=False
        ).last_hidden_state  # [B, T, width]
        # The hidden state before a caption token predicts it; only these are sent to the head.
        positions = (caption_start - 1)[:, None] + torch.arange(
            caption_width, device=source.device
        )[None]
        positions = positions.clamp(max=total - 1)  # [B, C]
        logits = self.language_model.lm_head(
            hidden.gather(1, positions[..., None].expand(-1, -1, width))
        )  # [B, C, vocabulary]
        with torch.autocast(device_type=logits.device.type, enabled=False):
            nll = F.cross_entropy(
                logits.float().flatten(0, 1),
                caption_ids.long().clamp(min=0).flatten(),
                reduction="none",
            ).view(batch, caption_width)
        return nll * caption_mask.bool()

    def forward_loss(self, batch: Mapping[str, Tensor]) -> Tensor:
        """The mean negative log-likelihood over the real caption tokens of the batch (every pair
        counts the same: the batch carries no per-pair weight)."""
        nll = self(
            batch["image_global"],
            batch["prompt_ids"],
            batch["prompt_mask"],
            batch["caption_ids"],
            batch["caption_mask"],
        )
        tokens = batch["caption_mask"].bool().sum().clamp(min=1)
        return nll.sum() / tokens
