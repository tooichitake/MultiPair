"""A tiny PCM-Net fit on the CPU for the loop tests: the real trainer on the small model of
``fakes.models``, batches that depend only on the step (two rows, as ``fakes.models.batch``) and a
decode whose captions depend on the weights, so that a window's score follows the training."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn

from caption_curation.config import Config, PcmnetConfig, TrainingConfig
from caption_curation.data.pairs import Pairs
from caption_curation.training.budget import FixedStepBudget
from caption_curation.training.kit import BatchSource, fit_identity
from caption_curation.training.pcmnet_trainer import PcmnetTrainer
from caption_curation.training.trainer_base import Trainer
from caption_curation.training.windows import WindowBenchmark
from fakes.fit import Spy, length_scorer, toy_benchmark, toy_pairs
from fakes.models import batch, small_model


class StepBatches:
    """The batches of the tiny PCM-Net fit: the batch of a step depends on the step only
    (``fakes.models.batch``), and ``assemble`` is what a spy wraps (it gets the step and the
    pair rows of the batch)."""

    def assemble(self, step: int, caption_rows, image_rows) -> dict[str, Tensor]:
        return batch(step)


class FakeBatches:
    """The loop's ``BatchSource``: the pairs ``positions`` of a window, one batch per step."""

    def __init__(self, pairs: Pairs, budget: FixedStepBudget, assembler) -> None:
        self.pairs, self.budget, self.assembler = pairs, budget, assembler

    def window(
        self, positions: np.ndarray, *, window: int, first_batch: int, device: torch.device
    ) -> Iterator[Mapping[str, Tensor]]:
        size, steps = self.budget.batch_size, self.budget.steps_per_window
        for local in range(first_batch, steps):
            rows = np.asarray(positions[local * size : (local + 1) * size])
            yield self.assembler.assemble(
                window * steps + local, self.pairs.caption_row[rows], self.pairs.image_row[rows]
            )


@dataclass(frozen=True)
class FakePcmnetKit:
    """A ``FitKit`` of the PCM-Net trainer without a feature store."""

    captioner: ClassVar[str] = "pcmnet"

    method: str
    pairs: Pairs
    budget: FixedStepBudget
    benchmarks: tuple[WindowBenchmark, ...]
    recipe: PcmnetConfig
    training: TrainingConfig
    spy: Spy | None = None

    def identity(self, seed: int) -> dict[str, str]:
        return fit_identity(
            self.pairs,
            self.budget,
            self.recipe,
            captioner=self.captioner,
            seed=seed,
            precision=self.training.precision,
        )

    def build_trainer(self, seed: int, identity: Mapping[str, str]) -> Trainer:
        tags = torch.as_tensor(
            np.random.default_rng(3).standard_normal((20, 512)), dtype=torch.float32
        )
        return PcmnetTrainer(
            small_model(torch.nn.functional.normalize(tags, dim=1)),
            seed=seed,
            total_steps=self.budget.total_steps,
            recipe=self.recipe,
            precision=self.training.precision,
            identity=identity,
        )

    @contextmanager
    def open_batches(self, seed: int) -> Iterator[BatchSource]:
        assembler = StepBatches()
        if self.spy is not None:
            self.spy.inner = assembler
            assembler = self.spy
        yield FakeBatches(self.pairs, self.budget, assembler)

    def decode(self, model: nn.Module, benchmark: WindowBenchmark) -> list[dict]:
        weight = float(sum(float(p.detach().double().sum()) for p in model.parameters()))
        return [
            {
                "image_id": image,
                "caption": f"w{int(abs(weight) * 1000) % 1000} {number}",
                "token_ids": [1, 0],
                "log_probability": -1.0 - number,
                "eos_reached": True,
            }
            for number, image in enumerate(benchmark.split.image_ids)
        ]


def toy_pcmnet_kit(
    config: Config,
    *,
    scorer=length_scorer,
    spy: Spy | None = None,
    steps: int = 4,
    pairs: int = 20,
    batch_size: int = 4,
) -> FakePcmnetKit:
    """The kit of the tiny PCM-Net fit: ``steps`` steps of ``batch_size`` pairs in each of the
    windows of ``config.training``."""
    return FakePcmnetKit(
        method="repair",
        pairs=toy_pairs(pairs),
        budget=FixedStepBudget(steps * batch_size, batch_size, config.training.windows),
        benchmarks=(toy_benchmark(scorer),),
        recipe=PcmnetConfig(warmup_steps=3),
        training=config.training,
        spy=spy,
    )
