"""The settings of PCM-Net (``PcmnetConfig``, ``[pcmnet]``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .captioner import CaptionerRecipe


@dataclass(frozen=True)
class PcmnetConfig(CaptionerRecipe):
    """The PCM-Net recipe with batch 128 (the user's choice; no non-inferiority evidence against
    the batch-32 recipe of the PCM-Net authors)."""

    title: ClassVar[str] = "PCM-Net"

    batch_size: int = 128  # samples per optimizer step (the PCM-Net authors use 32)
    warmup_steps: int = 2500  # steps of the Noam learning-rate warm-up (the authors use 10,000)
    adam_beta1: float = 0.6  # Adam beta1 (the authors use 0.9)
    adam_beta2: float = 0.996  # Adam beta2 (the authors use 0.999)
    adam_epsilon: float = 5e-9  # Adam epsilon (the authors use 1e-8)
    beam_size: int = 3  # beams of the decode
    max_length: int = 20  # tokens of the longest decoded caption
    # The same tokens as batch 32 on 12,028 images, about 7 times faster.
    decode_batch_size: int = 512
