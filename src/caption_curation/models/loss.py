"""The training loss of PCM-Net: label-smoothing KL with a pair weight and a focal factor."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor

if TYPE_CHECKING:
    from .pcmnet import PcmnetModelConfig

# The stored loss weights are divided by this before ``loss_alpha`` applies. It is PCM-Net's CLIP
# score factor (weight = 2.5 x cos for the original data, ``training.pcmnet_loss_weights``),
# defined here once. The 2.5 of the CLIPScore metric (``metrics.output_quality.CLIP_SCORE_WEIGHT``,
# Hessel et al.'s w) is a different quantity that happens to be equal; it is not tied to the
# training loss.
SCORE_SCALE = 2.5


def caption_loss(
    logits: Tensor, targets: Tensor, weights: Tensor, config: PcmnetModelConfig
) -> Tensor:
    """Label-smoothing KL divergence with a pair weight and a focal factor, PCM-Net's "batch" form.

    logits [B, L, vocabulary], targets [B, L] (negative = no target), weights [B] the pair's stored
    loss weight. In the authors' form the focal factor of every word multiplies the loss of every
    word of the batch and the mean runs over [words, words] pairs, which is the product of two
    means. The KL of a word against the smoothed target is written out over the classes, which
    leaves one sum of the log-probabilities and the label's log-probability. Label smoothing 0 is
    plain weighted cross-entropy; a batch without any target returns 0.
    """
    batch, length, vocabulary = logits.shape
    weights = torch.clamp((weights / SCORE_SCALE) * config.loss_alpha, min=0.0, max=1.0)
    weights = weights.unsqueeze(-1).expand(batch, length).reshape(-1)
    log_probabilities = F.log_softmax(logits.view(-1, vocabulary), dim=-1)
    targets = targets.view(-1)
    has_target = (targets >= 0).float()
    label_log_probability = log_probabilities.gather(1, targets.clamp(min=0).unsqueeze(-1)).squeeze(
        -1
    )
    focal = (1 - label_log_probability.exp()) ** config.focal_gamma
    smoothing = config.label_smoothing / (vocabulary - 1)
    confidence = 1.0 - config.label_smoothing
    # x ln x -> 0 as x -> 0: no smoothing leaves only the label's own term (math.log(0) raises)
    smoothing_entropy = (vocabulary - 1) * smoothing * math.log(smoothing) if smoothing > 0 else 0.0
    target_entropy = smoothing_entropy + confidence * math.log(confidence)
    kl = (
        target_entropy
        - smoothing * log_probabilities.sum(1)
        - (confidence - smoothing) * label_log_probability
    )
    count = has_target.sum()
    # a batch whose targets are all ignored has no loss (0), not 0 / 0; a real count is >= 1
    return (
        (kl * weights * has_target).sum()
        * (focal * has_target).sum()
        / (count * count).clamp(min=1.0)
    )
