"""What the tiny fits of both captioners share: pairs over 12 captions and 15 images, a scorer that
reads the captions, a benchmark of toy images and the spy that records the batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from caption_curation.benchmarks import benchmark_spec
from caption_curation.data.pairs import Pairs
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.metrics.coco import CaptionScores
from caption_curation.training.windows import SubsetScorer, WindowBenchmark
from fakes.vectors import features

CAPTIONS = 12  # captions of the toy pool


def toy_pairs(count: int = 20) -> Pairs:
    """``count`` pairs over the 12 captions (the first ones twice) and 15 images."""
    rng = np.random.default_rng(5)
    caption_row = np.sort(np.arange(count) % CAPTIONS).astype(np.int32)
    return Pairs(
        caption_row,
        rng.integers(0, 15, count).astype(np.int64),
        np.zeros(count, dtype=np.int16),
        np.ones(count, dtype=np.float32),
        np.zeros(count, dtype=np.int8),
    )


def length_scorer(predictions: dict[str, str], references: dict) -> CaptionScores:
    """A score that depends on what the model wrote: the total number of characters."""
    value = float(sum(len(caption) for caption in predictions.values()))
    ids = list(predictions)
    return CaptionScores(ids, {"CIDEr": value}, {"CIDEr": np.zeros(len(ids))})


def toy_benchmark(
    scorer=length_scorer,
    *,
    images: int = 7,
    name: str = "coco",
    subsets: dict | None = None,
    subset_scorer=None,
) -> WindowBenchmark:
    """A benchmark of ``images`` images (``v<n>`` for COCO, ``<name><n>`` for another); ``subsets``
    maps a subset name to the positions of its images, each scored by ``subset_scorer`` (the
    benchmark's ``scorer`` by default)."""
    prefix = "v" if name == "coco" else name
    ids = [f"{prefix}{index}" for index in range(images)]
    store = {"clip_patches": None, "clip_global": features(images, seed=9)}
    split = EvalSplit(name, ids, {key: ["x"] for key in ids}, None, store)
    scored = {
        subset: SubsetScorer(
            tuple(ids[position] for position in positions), subset_scorer or scorer
        )
        for subset, positions in (subsets or {}).items()
    }
    return WindowBenchmark(benchmark_spec(name), split, scorer, scored)


@dataclass
class Spy:
    """Wraps an assembler: records (step, caption rows, image rows) of every batch and may run a
    callback at a given step (the tests send a signal from it)."""

    inner: Any  # what the kit's batches assemble with: an object with ``assemble``
    calls: list[tuple[int, list[int], list[int]]]
    at_step: int | None = None
    callback: object = None

    def assemble(self, step, caption_rows, image_rows):
        self.calls.append((step, list(map(int, caption_rows)), list(map(int, image_rows))))
        if step == self.at_step and self.callback is not None:
            self.callback()
        return self.inner.assemble(step, caption_rows, image_rows)
