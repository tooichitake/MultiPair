"""A tiny ViECap model on the CPU, toy entity vocabularies and a toy batch (model, decoding and
fit tests): 2 GPT-2 layers of width 32, a vocabulary of 40 tokens (7 and 38 end a caption) and a
mapping network of 2 layers; the weights are redrawn with a large spread so that the output
distributions are far from uniform and a wrong index or mask changes the numbers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from caption_curation.config.viecap import RetrievalEntry, ViecapConfig, ViecapModelConfig
from caption_curation.data.viecap_text import PromptPieces
from caption_curation.models.viecap import ViecapModel
from caption_curation.training.viecap_decoder import EntityVocabulary, ViecapDecoder
from fakes.vectors import features, unit_rows

PERIOD = 7  # the token that decodes to "."
SPACED_PERIOD = 38  # the token that decodes to " ."
STOP_TOKENS = (PERIOD, SPACED_PERIOD)  # the two tokens that end a caption, as 13 and 764 of GPT-2

TINY = ViecapModelConfig(
    vocab_size=40,
    context_length=128,
    width=32,
    depth=2,
    heads=4,
    dropout=0.0,
    clip_dim=512,
    prefix_tokens=3,
    projector_layers=2,
    projector_heads=4,
    projector_mlp_ratio=2,
)


def tiny_model(config: ViecapModelConfig = TINY, *, seed: int = 0) -> ViecapModel:
    """A model in eval mode whose weights are drawn from a seeded generator (the global random
    state is left as it was)."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = ViecapModel(config)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    parameter.normal_(0.0, 0.3)
    return model.eval()


def toy_decode(token_ids: Sequence[int]) -> str:
    """Token ids -> text: every id is a word " W<id>", ``PERIOD`` is a full stop and
    ``SPACED_PERIOD`` a full stop after a space."""
    pieces = {PERIOD: ".", SPACED_PERIOD: " ."}
    return "".join(pieces.get(token, f" W{token}") for token in token_ids)


# The pieces of the hard prompt of the toy fits: "There are" 2 3, entity i = token 10 + i, "," 8,
# " in image." 4 5 6, " something" 9 (the prompt of no entity).
TOY_ENTITIES = 6
TOY_PIECES = PromptPieces(
    (2, 3), tuple((10 + index,) for index in range(TOY_ENTITIES)), (8,), (4, 5, 6), (9,)
)


def toy_decoder(banks: dict[str, np.ndarray] | None = None) -> ViecapDecoder:
    """A decoder with the toy vocabularies "coco80" and "vgoi" (``banks`` replaces their unit
    embeddings; by default six random rows each) over ``TOY_PIECES``."""
    banks = banks or {
        "coco80": unit_rows(TOY_ENTITIES, seed=1),
        "vgoi": unit_rows(TOY_ENTITIES, seed=2),
    }
    return ViecapDecoder.build(
        {name: EntityVocabulary(torch.as_tensor(bank), TOY_PIECES) for name, bank in banks.items()},
        toy_decode,
        STOP_TOKENS,
        model=TINY,
        device="cpu",
    )


def decode_recipe(
    *,
    beam_size: int = 3,
    max_length: int = 6,
    batch_size: int = 4,
    retrieval: dict[str, RetrievalEntry] | None = None,
) -> ViecapConfig:
    """The decoding settings of a ViECap profile (beam, token limit, chunk, retrieval entries)."""
    recipe = replace(
        ViecapConfig(), beam_size=beam_size, max_length=max_length, decode_batch_size=batch_size
    )
    return replace(recipe, retrieval=retrieval) if retrieval is not None else recipe


COCO = RetrievalEntry("coco80", 0.4, "beam")  # the entries of the profile defaults
VGOI = RetrievalEntry("vgoi", 0.2, "beam")


def decode(
    model: ViecapModel,
    count: int = 5,
    *,
    decoder: ViecapDecoder | None = None,
    retrieval: RetrievalEntry = COCO,
    image_global=None,
    image_ids: Sequence[str] | None = None,
    **settings,
) -> list[dict]:
    """``ViecapDecoder.decode`` of ``count`` toy images (by default with the toy decoder) with the
    given retrieval entry as the entry of the benchmark ``toy``; ``settings`` are the decoding
    keys of ``decode_recipe``."""
    return (decoder or toy_decoder()).decode(
        model,
        image_global=features(count) if image_global is None else image_global,
        image_ids=[f"img{index}" for index in range(count)] if image_ids is None else image_ids,
        benchmark="toy",
        recipe=decode_recipe(retrieval={"toy": retrieval}, **settings),
    )


def toy_batch(
    batch: int = 4, *, prompt_width: int = 9, caption_width: int = 7, seed: int = 0
) -> dict[str, torch.Tensor]:
    """A training batch with rows of different prompt and caption lengths (right padded with the
    id -1 and a false mask, as the assembler pads)."""
    rng = np.random.default_rng(seed)
    prompt = np.full((batch, prompt_width), -1, dtype=np.int64)
    caption = np.full((batch, caption_width), -1, dtype=np.int64)
    for row in range(batch):
        prompt_length = int(rng.integers(4, prompt_width + 1))
        caption_length = int(rng.integers(2, caption_width + 1))
        prompt[row, :prompt_length] = rng.integers(2, 30, prompt_length)
        caption[row, :caption_length] = rng.integers(0, 38, caption_length)
    return {
        "image_global": torch.as_tensor(10.0 * unit_rows(batch, seed=seed + 100)),
        "prompt_ids": torch.as_tensor(prompt),
        "prompt_mask": torch.as_tensor(prompt >= 0),
        "caption_ids": torch.as_tensor(caption),
        "caption_mask": torch.as_tensor(caption >= 0),
    }
