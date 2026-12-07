"""A tiny PCM-Net on the CPU and a two-row batch for it (checkpoint and trainer tests)."""

from __future__ import annotations

import numpy as np
import torch

from caption_curation.models.checkpoint import build_model
from caption_curation.models.pcmnet import PcmnetModelConfig

CONFIG = PcmnetModelConfig(vocab_size=40, encoder_layers=1, decoder_layers=1)


def small_model(tags: torch.Tensor) -> torch.nn.Module:
    """A one-layer model; ``tags`` [T, 512] are the tag embeddings."""
    rng = np.random.default_rng(0)
    heads = {
        "clip_ln_weight": np.ones(768, dtype=np.float32),
        "clip_ln_bias": np.zeros(768, dtype=np.float32),
        "clip_projection": (rng.standard_normal((768, 512)) / 28).astype(np.float32),
    }
    return build_model(CONFIG, heads, tags, "cpu")


def batch(seed: int) -> dict[str, torch.Tensor]:
    """Two rows: patches [2, 49, 768], global [2, 512], input and target ids [2, 20]."""
    rng = np.random.default_rng(seed)
    inputs = np.zeros((2, 20), dtype=np.int64)
    targets = np.full((2, 20), -1, dtype=np.int64)
    inputs[:, 1:6] = targets[:, :5] = rng.integers(1, 40, (2, 5))
    targets[:, 5] = 0
    return {
        "image_patches": torch.as_tensor(rng.standard_normal((2, 49, 768)), dtype=torch.float32),
        "image_global": torch.as_tensor(rng.standard_normal((2, 512)), dtype=torch.float32),
        "input_ids": torch.as_tensor(inputs),
        "target_ids": torch.as_tensor(targets),
        "loss_weights": torch.tensor([2.0, 3.0]),
    }
