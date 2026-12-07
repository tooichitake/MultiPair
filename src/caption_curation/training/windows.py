"""One window of a fit: decode every benchmark of the profile and score it.

At the end of each window the fit decodes the evaluated split of every benchmark of ``[evaluation]
benchmarks`` (the source's own first) with the same beam search, writes the predictions and the
per-image CIDEr, and scores the corpus: CIDEr only (every other metric is computed from the stored
predictions of the chosen window by stage 06). A benchmark with subsets (NoCaps: in, near, out)
is also scored on each subset as a corpus of its own images and references, with its own
document frequencies. Nothing here chooses anything: the window records are read afterwards
(``evaluation.selection``), and decoding never changes how the fit trains (the random state is
restored after every decode). The decode of a benchmark is the fit kit's: this module knows no
captioner.

Files of a window (``windows/window_NN/``)::

    <benchmark>/predictions.jsonl   one row per image in image-ID order
    <benchmark>/scores.npz          image_ids, per_image_CIDEr and, for a benchmark with subsets,
                                    subset (each image's subset name)
    summary.json                    written last: it marks a finished window

``scores.npz`` is deflate-compressed (its image IDs are the same in every window and compress to a
fifth).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from torch import nn

from ..benchmarks import BenchmarkSpec, benchmark_spec
from ..evaluation.splits import EvalSplit
from ..metrics.coco import CaptionScores
from ..utils.io import save_npz, write_json, write_jsonl
from ..utils.rng import restore_rng, rng_state

if TYPE_CHECKING:
    from .kit import FitKit

logger = logging.getLogger(__name__)

Scorer = Callable[[dict[str, str], dict[str, list[str]]], CaptionScores]


def window_directory(fit_directory: Path, window: int) -> Path:
    """``windows/window_NN/`` of a fit (``window`` is 1-based): the one spelling of the path, read
    by the loop that writes it and by stage 06."""
    return fit_directory / "windows" / f"window_{window:02d}"


@dataclass(frozen=True)
class SubsetScorer:
    """One subset of a benchmark: its image IDs (in the split's order) and the scorer built on its
    own references, so that CIDEr's document frequencies are those of the subset."""

    image_ids: tuple[str, ...]
    scorer: Scorer


@dataclass(frozen=True)
class WindowBenchmark:
    """One benchmark decoded in every window: its spec, its evaluated split with the scorer built
    on its own reference corpus and, for a benchmark with subsets, a scorer per subset (by subset
    name)."""

    spec: BenchmarkSpec
    split: EvalSplit
    scorer: Scorer
    subsets: Mapping[str, SubsetScorer] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.spec.name


@dataclass(frozen=True)
class BenchmarkScores:
    """The corpus score of a benchmark and of each of its subsets (by subset name)."""

    corpus: CaptionScores
    subsets: dict[str, CaptionScores]


def score_benchmark(
    benchmark: WindowBenchmark, predictions: list[dict[str, Any]]
) -> BenchmarkScores:
    """Score the predictions of a benchmark: the benchmark as one corpus, each subset as a corpus
    of the predictions of its own images."""
    captions = {row["image_id"]: row["caption"] for row in predictions}
    references = benchmark.split.references
    corpus = benchmark.scorer(captions, references)
    subsets = {
        name: scored.scorer(
            {image: captions[image] for image in scored.image_ids},
            {image: references[image] for image in scored.image_ids},
        )
        for name, scored in benchmark.subsets.items()
    }
    return BenchmarkScores(corpus, subsets)


def decode_and_score(
    decode: Callable[[nn.Module, WindowBenchmark], list[dict]],
    model: nn.Module,
    benchmark: WindowBenchmark,
    target: Path,
) -> dict[str, Any]:
    """Decode the complete split with ``decode`` (the fit kit's), write its predictions and
    per-image CIDEr under ``target`` and return the record of the benchmark: images, CIDEr (and
    that of each subset), seconds, mean log-probability, EOS rate. The random state is restored
    after the decode."""
    split = benchmark.split
    saved = rng_state()
    started = time.perf_counter()
    try:
        predictions = decode(model, benchmark)
    finally:
        restore_rng(saved)
    decode_seconds = time.perf_counter() - started
    write_jsonl(target / "predictions.jsonl", predictions)
    scores = score_benchmark(benchmark, predictions)
    arrays: dict[str, np.ndarray] = {
        "per_image_CIDEr": np.asarray(scores.corpus.per_image["CIDEr"], dtype=np.float64)
    }
    if benchmark.subsets:
        subset_of = {
            image: name for name, scored in benchmark.subsets.items() for image in scored.image_ids
        }
        arrays["subset"] = np.asarray([subset_of.get(image, "") for image in split.image_ids])
    save_npz(
        target / "scores.npz", compressed=True, image_ids=np.asarray(split.image_ids), **arrays
    )
    record: dict[str, Any] = {
        "split": benchmark.spec.split,
        "images": len(split.image_ids),
        "CIDEr": float(scores.corpus.corpus["CIDEr"]),
        "decode_seconds": decode_seconds,
        "score_seconds": time.perf_counter() - started - decode_seconds,
        "mean_log_probability": float(np.mean([row["log_probability"] for row in predictions])),
        "eos_rate": float(np.mean([row["eos_reached"] for row in predictions])),
    }
    if benchmark.subsets:
        record["subsets"] = {
            name: {
                "images": len(benchmark.subsets[name].image_ids),
                "CIDEr": float(scored.corpus["CIDEr"]),
            }
            for name, scored in scores.subsets.items()
        }
    return record


def score_window(
    kit: FitKit, model: nn.Module, *, window: int, step: int, directory: Path
) -> dict[str, Any]:
    """Decode and score every benchmark of ``kit`` with ``model`` at the end of window ``window``
    (1-based) and write the window's files under ``directory`` (``windows/window_NN/``); returns
    the content of ``summary.json``: the window, its step, its seconds and, by benchmark, the
    record of ``decode_and_score``. The summary is written last, so a window killed half-way is
    decoded again as a whole. The model is left in eval mode."""
    model.eval()
    started = time.perf_counter()
    records = {}
    for benchmark in kit.benchmarks:
        records[benchmark.name] = decode_and_score(
            kit.decode, model, benchmark, directory / benchmark.name
        )
        logger.info(
            "window %d: %s CIDEr %.4f", window, benchmark.name, records[benchmark.name]["CIDEr"]
        )
    summary = {
        "window": window,
        "step": step,
        "seconds": time.perf_counter() - started,
        "benchmarks": records,
    }
    write_json(directory / "summary.json", summary)
    return summary


def window_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The row of a window in ``job.json``: window, step and ``CIDEr``, the CIDEr of every domain
    of the window (each benchmark and each of its subsets) by domain name."""
    cider: dict[str, float] = {}
    for name, record in summary["benchmarks"].items():
        spec = benchmark_spec(name)
        cider[name] = record["CIDEr"]
        for subset, scored in record.get("subsets", {}).items():
            cider[spec.subset_domain(subset)] = scored["CIDEr"]
    return {"window": summary["window"], "step": summary["step"], "CIDEr": cider}
