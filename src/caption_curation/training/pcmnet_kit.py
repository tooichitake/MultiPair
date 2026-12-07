"""What one PCM-Net arm's fits are made of (``PcmnetKit``).

The captioner stage (``stages.captioner_pcmnet``) reads the stage outputs and builds the kit; the
loop (``training.loop``) trains from it and knows no run directory. A method's image index is the
pool images followed by the method's own generated images, so its ``pairs.npz`` image rows address
a concatenation of the pool feature segments and the arm's segments
(``data.feature_store.method_image_arrays``) without copying either. The per-pair loss weights are
``pcmnet_loss_weights.pair_loss_weights``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn

from ..config import PcmnetConfig, TrainingConfig
from ..data.datasets import PairFeatureDataset
from ..data.direct import DirectBatches, DirectLoader
from ..data.feature_store import RowArray
from ..data.pairs import Pairs
from ..data.prefetch import CUDADevicePrefetcher, to_device
from ..data.vocabulary import CaptionVocabulary
from ..models.checkpoint import build_model
from ..models.pcmnet import PcmnetModelConfig
from .budget import FixedStepBudget
from .kit import BatchSource, fit_identity
from .pcmnet_decode import decode_pcmnet
from .pcmnet_trainer import PcmnetTrainer
from .windows import WindowBenchmark

# How the batches of a fit are read (``data.direct.DirectLoader``): READ_THREADS threads read the
# rows straight into pinned memory, keeping PREFETCH_BATCHES batches in flight, and the device
# prefetcher pins at most MAX_PINNED_PREFETCH_BYTES. Speed settings: none of them changes a batch.
READ_THREADS = 16
PREFETCH_BATCHES = 8
MAX_PINNED_PREFETCH_BYTES = 1024**3


class PcmnetBatches:
    """The batches of a PCM-Net fit: rows read straight into pinned memory by the direct loader
    (entered once for the whole fit) and, on a CUDA device, uploaded one batch ahead."""

    def __init__(self, loader: DirectLoader) -> None:
        self.loader = loader

    def window(
        self, positions: np.ndarray, *, window: int, first_batch: int, device: torch.device
    ) -> Iterator[Mapping[str, Tensor]]:
        batches: DirectBatches = self.loader.window(positions, start_batch=first_batch)
        if device.type != "cuda":
            yield from (to_device(batch, device) for batch in batches)
            return
        prefetcher = CUDADevicePrefetcher(
            batches, device=device, max_prefetch_bytes=MAX_PINNED_PREFETCH_BYTES
        )
        try:
            yield from prefetcher
        finally:
            prefetcher.close()  # also closes the direct loader's batches of this window


@dataclass(frozen=True)
class PcmnetKit:
    """The inputs of the fits of one arm. ``image_patches`` and ``image_global`` are the CLIP
    feature arrays over the arm's image index, ``input_ids`` and ``target_ids`` the caption tokens
    (row-aligned with the caption table), ``loss_weights`` one weight per pair; ``device`` is the
    device the fits train on (``[experiment] device``)."""

    captioner: ClassVar[str] = "pcmnet"

    method: str
    pairs: Pairs
    budget: FixedStepBudget
    benchmarks: tuple[WindowBenchmark, ...]
    recipe: PcmnetConfig
    training: TrainingConfig
    device: str
    image_patches: RowArray
    image_global: RowArray
    input_ids: RowArray
    target_ids: RowArray
    loss_weights: np.ndarray
    model_config: PcmnetModelConfig
    vocabulary: CaptionVocabulary
    tags: Tensor
    heads: dict[str, np.ndarray]

    def identity(self, seed: int) -> dict[str, str]:
        return fit_identity(
            self.pairs,
            self.budget,
            self.recipe,
            captioner=self.captioner,
            seed=seed,
            precision=self.training.precision,
            weights=(self.loss_weights,),
        )

    def build_trainer(self, seed: int, identity: Mapping[str, str]) -> PcmnetTrainer:
        model = build_model(self.model_config, self.heads, self.tags, self.device)
        return PcmnetTrainer(
            model,
            seed=seed,
            total_steps=self.budget.total_steps,
            recipe=self.recipe,
            precision=self.training.precision,
            identity=identity,
        )

    @contextmanager
    def open_batches(self, seed: int) -> Iterator[BatchSource]:
        dataset = PairFeatureDataset.build(
            image_patches=self.image_patches,
            image_global=self.image_global,
            input_ids=self.input_ids,
            target_ids=self.target_ids,
            image_rows=self.pairs.image_row,
            caption_rows=self.pairs.caption_row.astype(np.int64),
            scores=self.loss_weights,
        )
        with DirectLoader(
            dataset,
            batch_size=self.budget.batch_size,
            threads=READ_THREADS,
            prefetch_batches=PREFETCH_BATCHES,
        ) as loader:
            yield PcmnetBatches(loader)

    def decode(self, model: nn.Module, benchmark: WindowBenchmark) -> list[dict]:
        split = benchmark.split
        return decode_pcmnet(
            model,
            image_patches=split.clip_patches,
            image_global=split.clip_global,
            image_ids=split.image_ids,
            vocabulary=self.vocabulary,
            recipe=self.recipe,
        )
