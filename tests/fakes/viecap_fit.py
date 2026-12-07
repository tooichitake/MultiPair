"""A tiny ViECap fit on the CPU: toy arrays and pairs, the tiny model of ``viecap_model``, a scorer
and a kit for ``training.loop.train``.

The arrays have 12 captions of 2 to 7 tokens, up to 4 of 6
entities each (some captions have none), and the hard prompt of ``viecap_model.TOY_PIECES``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from caption_curation.config import Config
from caption_curation.config.viecap import ViecapConfig, ViecapModelConfig
from caption_curation.data.viecap_arrays import PADDING, ViecapArrays
from caption_curation.training.budget import FixedStepBudget
from caption_curation.training.kit import BatchSource
from caption_curation.training.viecap_batches import ViecapBatchAssembler
from caption_curation.training.viecap_kit import ViecapKit
from fakes.fit import CAPTIONS, Spy, length_scorer, toy_benchmark, toy_pairs
from fakes.vectors import features
from fakes.viecap_model import TINY, TOY_ENTITIES, TOY_PIECES, tiny_model, toy_decoder

MAX_ENTITIES, MAX_TOKENS = 4, 7
TINY_DROPOUT = replace(TINY, dropout=0.1)  # GPT-2's dropout draws from the global random state


def toy_arrays(*, seed: int = 0) -> ViecapArrays:
    rng = np.random.default_rng(seed)
    caption_ids = np.full((CAPTIONS, MAX_TOKENS), PADDING, dtype=np.int32)
    caption_length = rng.integers(2, MAX_TOKENS + 1, CAPTIONS).astype(np.int16)
    entity_ids = np.full((CAPTIONS, MAX_ENTITIES), PADDING, dtype=np.int32)
    entity_count = rng.integers(0, MAX_ENTITIES + 1, CAPTIONS).astype(np.int8)
    entity_count[:2] = (0, MAX_ENTITIES)  # one caption without entity, one with all slots
    for row in range(CAPTIONS):
        length = int(caption_length[row])
        caption_ids[row, :length] = rng.integers(0, 38, length)
        count = int(entity_count[row])
        entity_ids[row, :count] = rng.choice(TOY_ENTITIES, count, replace=False)
    table = tuple(f"entity{index}" for index in range(TOY_ENTITIES))
    pieces = np.asarray(TOY_PIECES.entities, dtype=np.int32)
    return ViecapArrays(
        caption_ids,
        caption_length,
        entity_ids,
        entity_count,
        table,
        pieces,
        identity="toy-arrays",
        directory=Path(),
        record={},
    )


def toy_viecap_config(**fields: object) -> ViecapConfig:
    return replace(ViecapConfig(), **{"max_entities": MAX_ENTITIES, **fields})


def toy_assembler(*, seed: int = 1234, images: int = 15, **fields: object) -> ViecapBatchAssembler:
    return ViecapBatchAssembler(
        toy_arrays(), TOY_PIECES, features(images), toy_viecap_config(**fields), seed=seed
    )


def toy_config(*, windows: int = 2, steps: int = 4, batch: int = 4, **training: object) -> Config:
    """Four-sample batches, ``steps`` steps in each of ``windows`` windows, strict FP32."""
    base = Config()
    return replace(
        base,
        # a toy fit trains on the CPU under no protocol
        experiment=replace(base.experiment, device="cpu", smoke=True),
        training=replace(
            base.training,
            windows=windows,
            precision="fp32",
            **training,
        ),
        viecap=toy_viecap_config(
            learning_rate=1e-3,
            batch_size=batch,
            warmup_steps=3,
            beam_size=2,
            max_length=5,
            decode_batch_size=4,
        ),
    )


@dataclass(frozen=True)
class SpiedKit(ViecapKit):
    """A ViECap kit whose assembler is wrapped by ``spy``."""

    spy: Spy | None = None

    @contextmanager
    def open_batches(self, seed: int) -> Iterator[BatchSource]:
        with super().open_batches(seed) as batches:
            if self.spy is not None:
                self.spy.inner = batches.assembler
                batches.assembler = self.spy
            yield batches


def toy_kit(
    config: Config,
    *,
    scorer=length_scorer,
    model_config: ViecapModelConfig = TINY_DROPOUT,
    spy: Spy | None = None,
    steps: int = 4,
    pairs: int = 20,
) -> SpiedKit:
    """The kit of the tiny fit; ``spy`` records the batches."""
    batch = config.viecap.batch_size
    return SpiedKit(
        method="repair",
        pairs=toy_pairs(pairs),
        budget=FixedStepBudget(steps * batch, batch, config.training.windows),
        benchmarks=(toy_benchmark(scorer),),
        viecap=config.viecap,
        training=config.training,
        device=config.experiment.device,
        arrays=toy_arrays(),
        pieces=TOY_PIECES,
        images=features(15),
        decoder=toy_decoder(),
        build_model=lambda device: tiny_model(model_config).to(device),
        spy=spy,
    )
