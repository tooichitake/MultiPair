"""What one ViECap arm's fits are made of (``ViecapKit``).

The captioner stage (``stages.captioner_viecap``) reads the stage outputs and builds the kit;
the loop (``training.loop``) trains from it and knows no run directory. Besides the common
identity keys (``training.kit``) a ViECap fit is identified by its arrays cache (the caption tokens
and nouns the batches are built from).

A batch is built by a ``ViecapBatchAssembler`` in the fit's process (one batch of 80 rows is a few
milliseconds of work, there is no reader pool). The step number that keys the entity masks is the
global zero-based index of the step that consumes the batch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn

from ..config import TrainingConfig
from ..config.viecap import ViecapConfig
from ..data.feature_store import RowArray
from ..data.pairs import Pairs
from ..data.prefetch import to_device
from ..data.viecap_arrays import ViecapArrays
from ..data.viecap_text import PromptPieces
from ..models.viecap import ViecapModel
from .budget import FixedStepBudget
from .kit import BatchSource, fit_identity
from .viecap_batches import ViecapBatchAssembler
from .viecap_decoder import ViecapDecoder
from .viecap_trainer import ViecapTrainer
from .windows import WindowBenchmark


class ViecapBatches:
    """The batches of a ViECap fit: the assembler of its seed over the arm's pairs."""

    def __init__(
        self, assembler: ViecapBatchAssembler, pairs: Pairs, budget: FixedStepBudget
    ) -> None:
        self.assembler, self.pairs, self.budget = assembler, pairs, budget

    def window(
        self, positions: np.ndarray, *, window: int, first_batch: int, device: torch.device
    ) -> Iterator[Mapping[str, Tensor]]:
        steps, size = self.budget.steps_per_window, self.budget.batch_size
        for local in range(first_batch, steps):
            chosen = np.asarray(positions[local * size : (local + 1) * size])
            batch = self.assembler.assemble(
                window * steps + local,
                self.pairs.caption_row[chosen],
                self.pairs.image_row[chosen],
            )
            yield to_device(batch, device)


@dataclass(frozen=True)
class ViecapKit:
    """The inputs of the fits of one arm.

    ``pairs`` are the arm's pairs (image rows address the pool, then the arm's renders, in
    ``images``, the CLIP global vectors); ``arrays`` and ``pieces`` build the caption target and the
    hard prompt of a pair; ``decoder`` decodes the benchmarks of a window; ``device`` is the device
    the fits train on (``[experiment] device``) and ``build_model(device)`` returns a freshly
    initialised model on it (FP32, GPT-2 loaded), called right after the fit's seed is set.
    """

    captioner: ClassVar[str] = "viecap"

    method: str
    pairs: Pairs
    budget: FixedStepBudget
    benchmarks: tuple[WindowBenchmark, ...]
    viecap: ViecapConfig
    training: TrainingConfig
    device: str
    arrays: ViecapArrays
    pieces: PromptPieces
    images: RowArray
    decoder: ViecapDecoder
    build_model: Callable[[str], ViecapModel]

    def identity(self, seed: int) -> dict[str, str]:
        return fit_identity(
            self.pairs,
            self.budget,
            self.viecap,
            captioner=self.captioner,
            seed=seed,
            precision=self.training.precision,
            arrays=self.arrays.identity,
        )

    def build_trainer(self, seed: int, identity: Mapping[str, str]) -> ViecapTrainer:
        return ViecapTrainer(
            self.build_model(self.device),
            viecap=self.viecap,
            precision=self.training.precision,
            total_steps=self.budget.total_steps,
            seed=seed,
            device=self.device,
            identity=identity,
        )

    @contextmanager
    def open_batches(self, seed: int) -> Iterator[BatchSource]:
        assembler = ViecapBatchAssembler(
            self.arrays, self.pieces, self.images, self.viecap, seed=seed
        )
        yield ViecapBatches(assembler, self.pairs, self.budget)

    def decode(self, model: nn.Module, benchmark: WindowBenchmark) -> list[dict]:
        split = benchmark.split
        return self.decoder.decode(
            model,
            image_global=split.clip_global,
            image_ids=split.image_ids,
            benchmark=benchmark.name,
            recipe=self.viecap,
        )
