"""``caption_loss``: its edge cases (no label smoothing, a batch without any target)."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from caption_curation.models.loss import caption_loss
from caption_curation.models.pcmnet import PcmnetModelConfig

VOCABULARY = 7


def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 4, VOCABULARY, generator=generator)
    targets = torch.randint(0, VOCABULARY, (3, 4), generator=generator)
    return logits, targets, torch.tensor([2.5, 1.0, 0.0])


def test_no_label_smoothing_is_a_weighted_cross_entropy_and_not_an_error() -> None:
    logits, targets, weights = batch()
    config = PcmnetModelConfig(label_smoothing=0.0, focal_gamma=0.0, loss_alpha=2.5)
    loss = caption_loss(logits, targets, weights, config)
    assert torch.isfinite(loss)
    # with gamma 0 the focal factor is 1, so the loss is the mean pair weight x the weighted NLL
    pair_weight = torch.clamp(weights, 0.0, 1.0).unsqueeze(-1).expand(3, 4)
    nll = F.cross_entropy(logits.reshape(-1, VOCABULARY), targets.reshape(-1), reduction="none")
    expected = (nll * pair_weight.reshape(-1)).sum() * 12 / (12 * 12)
    torch.testing.assert_close(loss, expected)


def test_a_batch_with_every_target_ignored_has_zero_loss() -> None:
    logits, _, weights = batch()
    ignored = torch.full((3, 4), -1)
    for smoothing in (0.0, 0.1):
        config = PcmnetModelConfig(label_smoothing=smoothing)
        loss = caption_loss(logits, ignored, weights, config)
        assert loss.item() == 0.0


def test_ignored_words_do_not_change_the_loss_of_the_others() -> None:
    logits, targets, weights = batch()
    config = PcmnetModelConfig()
    partly = targets.clone()
    partly[:, 3] = -1
    with_padding = caption_loss(logits, partly, weights, config)
    without_padding = caption_loss(
        logits[:, :3].contiguous(), targets[:, :3].contiguous(), weights, config
    )
    torch.testing.assert_close(with_padding, without_padding)


def test_label_smoothing_outside_zero_to_below_one_is_refused() -> None:
    import pytest

    for value in (-0.1, 1.0, 2.0):
        with pytest.raises(ValueError, match="label_smoothing"):
            PcmnetModelConfig(label_smoothing=value)
    assert PcmnetModelConfig(label_smoothing=0.0).label_smoothing == 0.0
