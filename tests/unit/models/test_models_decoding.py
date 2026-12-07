"""Beam search over a tiny model."""

from __future__ import annotations

import torch

from fakes.models import batch, small_model


def test_beam_search_returns_one_sentence_per_image_and_normalizes_the_tag_buffer() -> None:
    from caption_curation.models.decoding import beam_search

    model = small_model(torch.randn(20, 512)).eval()
    before = model.visual_embed.tag_vocab_embed.clone()
    item = batch(0)
    tokens, scores = beam_search(
        model, item["image_patches"], item["image_global"], beam_size=2, max_length=20
    )
    assert tokens.shape == (2, 20) and scores.shape == (2, 20)
    # the recorded arithmetic; training.pcmnet_decode.decode_pcmnet restores the buffer afterwards
    assert not torch.equal(model.visual_embed.tag_vocab_embed, before)
