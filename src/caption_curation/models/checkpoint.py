"""Building a PCM-Net and restoring it from a checkpoint."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from .pcmnet import PCMNET_COMMIT, PCMNet, PcmnetModelConfig


def nonpersistent_buffers(model: nn.Module) -> dict[str, Tensor]:
    """The buffers ``state_dict`` leaves out (the tag buffer that changes during training)."""
    return {
        f"{path}.{name}" if path else name: module._buffers[name]
        for path, module in model.named_modules()
        for name in sorted(module._non_persistent_buffers_set)
    }


def restore_model_state(model: PCMNet, checkpoint: Mapping) -> None:
    """Load parameters and the mutable nonpersistent buffers of a complete checkpoint."""
    if (
        checkpoint.get("upstream_commit") != PCMNET_COMMIT
        or PcmnetModelConfig.from_checkpoint(checkpoint["config"]) != model.config
    ):
        raise ValueError("The checkpoint belongs to another PCM-Net configuration")
    buffers = nonpersistent_buffers(model)
    saved = checkpoint["nonpersistent_buffers"]
    if set(saved) != set(buffers):
        raise ValueError("Checkpoint nonpersistent buffers do not match the model")
    model.load_state_dict(checkpoint["model"], strict=True)
    with torch.no_grad():
        for name, buffer in buffers.items():
            buffer.copy_(saved[name].to(buffer.device))


def build_model(
    config: PcmnetModelConfig, heads: Mapping[str, np.ndarray], tags: Tensor, device: str
) -> PCMNet:
    return PCMNet(
        config,
        tag_embeddings=tags,
        clip_ln_weight=heads["clip_ln_weight"],
        clip_ln_bias=heads["clip_ln_bias"],
        clip_projection=heads["clip_projection"],
    ).to(device)
