"""The PCM-Net decode of a window: one record per image in order, independent of the chunking, the
tag buffer of the model restored afterwards."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from caption_curation.config import PcmnetConfig
from caption_curation.data.feature_store import RowArray
from caption_curation.data.vocabulary import CaptionVocabulary
from caption_curation.training.pcmnet_decode import decode_pcmnet
from fakes.models import small_model

IMAGES = 5
VOCABULARY = CaptionVocabulary(tuple(f"w{n}" for n in range(40)))


def decode(model, *, batch_size: int) -> list[dict]:
    rng = np.random.default_rng(1)
    return decode_pcmnet(
        model,
        image_patches=RowArray.of(rng.standard_normal((IMAGES, 49, 768)).astype(np.float16)),
        image_global=RowArray.of(rng.standard_normal((IMAGES, 512)).astype(np.float16)),
        image_ids=[f"i{n}" for n in range(IMAGES)],
        vocabulary=VOCABULARY,
        recipe=dataclasses.replace(PcmnetConfig(), decode_batch_size=batch_size, beam_size=2),
    )


def test_every_image_has_one_record_in_order_whatever_the_chunk_size():
    model = small_model(torch.nn.functional.normalize(torch.randn(20, 512), dim=1))
    whole, chunked = decode(model, batch_size=IMAGES), decode(model, batch_size=2)
    assert [row["image_id"] for row in chunked] == [f"i{n}" for n in range(IMAGES)]
    assert set(chunked[0]) == {"image_id", "caption", "token_ids", "log_probability", "eos_reached"}
    for left, right in zip(whole, chunked, strict=True):
        assert left["token_ids"] == right["token_ids"] and left["caption"] == right["caption"]
        assert abs(left["log_probability"] - right["log_probability"]) < 1e-3


def test_the_tag_buffer_and_the_eval_mode_are_left_as_the_decode_found_them():
    model = small_model(torch.nn.functional.normalize(torch.randn(20, 512), dim=1)).train()
    before = model.visual_embed.tag_vocab_embed.clone()
    decode(model, batch_size=2)
    assert torch.equal(model.visual_embed.tag_vocab_embed, before) and not model.training
