"""Decode the evaluated split of a benchmark with PCM-Net's beam search (what the PCM-Net kit
decodes at the end of every window)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..config import PcmnetConfig
from ..data.feature_store import RowArray
from ..data.prefetch import to_device
from ..data.vocabulary import CaptionVocabulary
from ..models.decoding import BOS_EOS, beam_search
from ..models.pcmnet import PCMNet


def decode_pcmnet(
    model: PCMNet,
    *,
    image_patches: RowArray,
    image_global: RowArray,
    image_ids: Sequence[str],
    vocabulary: CaptionVocabulary,
    recipe: PcmnetConfig,
) -> list[dict]:
    """One prediction per image: caption, token IDs, summed log-probability, EOS reached; the beam
    size, the length limit and the batch size come from ``recipe``. The model is left in eval
    mode and its tag buffer as it was."""
    model.eval()
    tag_buffer = model.visual_embed.tag_vocab_embed
    saved_tags = tag_buffer.clone()
    predictions = []
    try:
        for start in range(0, len(image_ids), recipe.decode_batch_size):
            chunk = np.arange(start, min(start + recipe.decode_batch_size, len(image_ids)))
            batch = to_device(
                {
                    "image_patches": torch.from_numpy(image_patches.take(chunk)),
                    "image_global": torch.from_numpy(image_global.take(chunk)),
                },
                model.device,
            )
            tokens, word_scores = beam_search(
                model,
                batch["image_patches"],
                batch["image_global"],
                beam_size=recipe.beam_size,
                max_length=recipe.max_length,
            )
            logprobs = word_scores.sum(-1).cpu().tolist()
            keys = image_ids[start : start + len(chunk)]
            for key, ids, score in zip(keys, tokens.cpu().tolist(), logprobs, strict=True):
                predictions.append(
                    {
                        "image_id": key,
                        "caption": vocabulary.decode(ids),
                        "token_ids": ids,
                        "log_probability": float(score),
                        "eos_reached": BOS_EOS in ids,
                    }
                )
    finally:
        tag_buffer.copy_(saved_tags)
    return predictions
