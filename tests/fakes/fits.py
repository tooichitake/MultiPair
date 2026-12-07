"""Fit records and evaluation contexts shared by the stage-05 and stage-06 tests (no model, no
GPU)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from caption_curation.benchmarks import benchmark_spec
from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.data.pairs import Pairs
from caption_curation.metrics.coco import CaptionScores
from caption_curation.registry import method_spec
from caption_curation.stages import layout
from caption_curation.utils.io import write_json, write_jsonl

IMAGES = [f"img{index:02d}" for index in range(40)]


FLICKR = [f"f{index:02d}" for index in range(30)]


DOMAIN_IMAGES = {
    "coco": IMAGES,
    "flickr30k": FLICKR,
    "nocaps": IMAGES[:12],
    "nocaps-in": IMAGES[:4],
    "nocaps-near": IMAGES[4:8],
    "nocaps-out": IMAGES[8:12],
}


def caption(arm: str, value: float, number: int) -> str:
    """The caption the fake scorer reads ``value`` from."""
    return f"{arm} {value!r} {number}"


def fake_corpus_scores(
    predictions: Mapping[str, str], metrics: Sequence[str] = ("Bleu_4", "CIDEr")
) -> CaptionScores:
    """The scores of fake captions: the per-image CIDEr is the number in the caption, BLEU-4 a tenth
    of it."""
    cider = np.asarray([float(text.split()[1]) for text in predictions.values()])
    per_image = {"CIDEr": cider, "Bleu_4": cider / 10}
    return CaptionScores(
        list(predictions),
        {name: float(np.mean(per_image[name])) for name in metrics},
        {name: per_image[name] for name in metrics},
    )


def make_ctx(
    root: Path,
    method: str = "sync",
    *,
    seeds: tuple[int, ...] = (1234,),
    methods: tuple[str, ...] | None = None,
    **evaluation: Any,
) -> RunContext:
    """The evaluation context of one arm (two windows, the seeds given) of a smoke profile: it
    expects fits without a protocol record (``write_fit``'s default); a test of a formal profile
    patches ``require_protocol`` of the stage."""
    config = Config()
    options = {"metrics": ("Bleu_4", "CIDEr"), **evaluation}
    training = dataclasses.replace(config.training, seeds=seeds, windows=2)
    if methods is not None:  # the arms of the profile
        training = dataclasses.replace(training, methods=methods)
    config = dataclasses.replace(
        config,
        experiment=dataclasses.replace(config.experiment, smoke=True),  # no protocol record
        training=training,
        evaluation=dataclasses.replace(config.evaluation, **options),
    )
    return RunContext(root, config, "evaluation", method)


def write_pairs(ctx: RunContext, method: str) -> None:
    """The arm's pairs, so that the review can show their image reuse (the producing stage is
    complete)."""
    producer = method_spec(method).producer
    directory = ctx.stage_directory(producer, method if producer == "pairing" else None)
    write_json(directory / "receipt.json", {"status": "complete"})
    rows = np.arange(10)
    Pairs(
        rows.astype(np.int32),
        (rows % 4).astype(np.int64),
        np.zeros(10, np.int16),
        np.ones(10, np.float32),
        np.zeros(10, np.int8),
    ).save(layout.pairs_path(ctx, method))


def write_fit(
    ctx: RunContext,
    method: str,
    seed: int,
    *,
    status: str = "complete",
    cider: dict[str, tuple[float, float]] | None = None,
    protocol: str | None = None,
    pairs: bool = True,
) -> Path:
    """A finished fit of two windows (steps 5 and 10) that stored the predictions of every
    benchmark of the profile at both windows, and the CIDEr its windows recorded.

    ``cider`` maps a benchmark to its CIDEr in the two windows (the own benchmark defaults to 0.4
    and 0.5 + seed / 1e5, the others to 0.1 and 0.2); every caption of the benchmark in a window
    carries that number, which the fake scorer of the tests reads back, so the stored CIDEr of the
    window and of each NoCaps subset is what the stage recomputes. ``protocol`` is the fit's
    ``protocol_sha256``."""
    directory = layout.fit_dir(ctx, method, seed)
    own, *others = ctx.config.evaluation.benchmarks
    values = {own: (0.4, 0.5 + seed / 1e5), **dict.fromkeys(others, (0.1, 0.2)), **(cider or {})}
    steps = {1: 5, 2: 10}
    rows = {1: {}, 2: {}}
    for window in (1, 2):
        for name in ctx.config.evaluation.benchmarks:
            ids = DOMAIN_IMAGES[name]
            predictions = [
                {
                    "image_id": image,
                    "caption": caption(method, values[name][window - 1], number),
                    "token_ids": [1, 0],
                    "log_probability": -1.5,
                    "eos_reached": True,
                }
                for number, image in enumerate(ids)
            ]
            write_jsonl(
                layout.window_benchmark_dir(directory, window, name) / "predictions.jsonl",
                predictions,
            )
            for domain in benchmark_spec(name).domains():
                wanted = set(DOMAIN_IMAGES[domain])
                rows[window][domain] = fake_corpus_scores(
                    {
                        row["image_id"]: row["caption"]
                        for row in predictions
                        if row["image_id"] in wanted
                    }
                ).corpus["CIDEr"]
    best = max((1, 2), key=lambda window: (rows[window][own], -window))

    def kept(window: int) -> dict:
        return {
            "benchmark": own,
            "window": window,
            "step": steps[window],
            "CIDEr": rows[window][own],
            "path": f"checkpoints/window-{window:02d}.weights.pt",
            "sha256": f"sha-{method}-{seed}-{window}",
        }

    write_json(
        directory / "job.json",
        {
            "status": status,
            "captioner": "pcmnet",
            "method": method,
            "seed": seed,
            "benchmarks": list(ctx.config.evaluation.benchmarks),
            "own_benchmark": own,
            "windows": [
                {"window": window, "step": steps[window], "CIDEr": rows[window]}
                for window in (1, 2)
            ],
            "best": kept(best),
            "last": kept(2),
            "pairs": 64,
            "train_seconds": 12.5,
            "protocol_sha256": protocol,
        },
    )
    if pairs:
        write_pairs(ctx, method)
    return directory


PROFILE_ARMS = ("sync", "flow", "repair_random")  # the arms of ``arm_ctx``'s profile


def arm_ctx(root: Path, method: str, **evaluation: Any) -> RunContext:
    """A COCO source whose arms are decoded on COCO, Flickr30k and NoCaps; the profile trains
    ``PROFILE_ARMS``."""
    options = {"benchmarks": ("coco", "flickr30k", "nocaps"), **evaluation}
    return make_ctx(root, method, methods=PROFILE_ARMS, **options)


def write_training_logs(directory, *, steps=40, windows=3, extra=False):
    """The step events, resource events and window summaries a real fit writes into ``directory``
    (what the training figures and the training stage read), and a job-like record of the fit."""
    rng = np.random.default_rng(0)
    write_jsonl(
        directory / "step_events.jsonl",
        (
            {
                "step": step,
                "loss": 8.0 * np.exp(-step / 15) + 2 + 0.1 * rng.random(),
                "learning_rate": 1e-4 * min(step / 10, 1.0),
                "gradient_norm": 10.0 / step,
                "step_seconds": 0.5,
                "loader_wait_seconds": 0.01,
                "window": 1,
            }
            for step in range(1, steps + 1)
        ),
    )
    write_jsonl(
        directory / "resource_events.jsonl",
        [
            {"step": 4, "process_tree_pss_bytes": 2 * 2**30},
            {"step": 8, "process_tree_pss_bytes": 3 * 2**30},
            {"step": 12, "process_tree_pss_bytes": 2**30, "host_available_bytes": 1},
        ],
    )
    for window in range(1, windows + 1):
        write_json(
            directory / f"windows/window_{window:02d}/summary.json",
            {"window": window, "step": 10 * window, "seconds": 10.0 * window, "benchmarks": {}},
        )
    benchmarks = ["coco", "flickr30k"] if extra else ["coco"]
    rows = [
        {"window": w, "step": 10 * w, "CIDEr": {"coco": 0.5 + 0.1 * w}}
        for w in range(1, windows + 1)
    ]
    if extra:  # the other benchmark peaks in the middle window, the own one in the last
        for row, value in zip(rows, (0.30, 0.45, 0.40), strict=False):
            row["CIDEr"]["flickr30k"] = value
    last = {
        "benchmark": "coco",
        "window": windows,
        "step": 10 * windows,
        "CIDEr": rows[-1]["CIDEr"]["coco"],
        "path": f"checkpoints/window-{windows:02d}.weights.pt",
        "sha256": "c",
    }
    return {
        "method": "sync",
        "seed": 1234,
        "steps": steps,
        "benchmarks": benchmarks,
        "own_benchmark": "coco",
        "windows": rows,
        "best": last,
        "last": last,
        "train_seconds": 7200.0,
        "passes_over_pairs": 2.5,
    }
