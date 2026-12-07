"""A tiny PCM-Net project for stage 05 on the CPU: two windows of two steps over eight pairs of
random features, two benchmarks with scorers that give fixed scores, and the configuration of the
fit."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch

from caption_curation.benchmarks import benchmark_spec
from caption_curation.config import Config
from caption_curation.data.feature_store import FEATURE_MAP_DTYPE, RowArray
from caption_curation.data.pairs import Pairs
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.metrics.coco import CaptionScores
from caption_curation.models.pcmnet import PcmnetModelConfig
from caption_curation.training.budget import FixedStepBudget
from caption_curation.training.pcmnet_kit import PcmnetKit
from caption_curation.training.windows import WindowBenchmark

OFFICIAL = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")

# --------------------------------------------------------------------------------------------------
# Stage 05: a tiny fit with the real loop
# --------------------------------------------------------------------------------------------------

PAIRS = 8


def cider_scorer(value: float | None = None):
    """A scorer that gives every window ``value`` (default: 0.5 plus the number of images / 100)."""

    def score(predictions, refs):
        cider = 0.5 + len(predictions) / 100 if value is None else value
        return CaptionScores(list(predictions), {"CIDEr": cider}, {"CIDEr": np.ones(2)})

    return score


def tiny_kit(root: Path, *, own=None, extra=None) -> PcmnetKit:
    """Two windows of two steps over eight pairs of random features (a one-layer PCM-Net), with
    the evaluated splits of COCO (the own benchmark) and Flickr30k."""
    rng = np.random.default_rng(0)

    def mapped(name: str, array: np.ndarray) -> RowArray:
        np.save(root / f"{name}.npy", array)
        return RowArray.of(np.load(root / f"{name}.npy", mmap_mode="r"))

    inputs = np.zeros((PAIRS, 20), dtype=np.int64)
    targets = np.full((PAIRS, 20), -1, dtype=np.int64)
    inputs[:, 1:6] = targets[:, :5] = rng.integers(1, 40, (PAIRS, 5))
    targets[:, 5] = 0
    patches = mapped("patches", rng.standard_normal((PAIRS, 49, 768)).astype(FEATURE_MAP_DTYPE))
    globals_ = mapped("globals", rng.standard_normal((PAIRS, 512)).astype(FEATURE_MAP_DTYPE))
    config = tiny_cpu_config()
    return PcmnetKit(
        method="sync",
        pairs=Pairs(
            np.arange(PAIRS, dtype=np.int32),
            np.arange(PAIRS, dtype=np.int64),
            np.zeros(PAIRS, np.int16),
            np.ones(PAIRS, np.float32),
            np.zeros(PAIRS, np.int8),
        ),
        budget=FixedStepBudget(PAIRS, 4, 2),
        benchmarks=(
            WindowBenchmark(
                benchmark_spec("coco"),
                EvalSplit(
                    "coco",
                    ["a", "b"],
                    {"a": ["x"], "b": ["y"]},
                    None,
                    {"clip_patches": patches, "clip_global": globals_},
                ),
                own or cider_scorer(),
            ),
            WindowBenchmark(
                benchmark_spec("flickr30k"),
                EvalSplit(
                    "flickr30k",
                    ["c", "d"],
                    {"c": ["x"], "d": ["y"]},
                    None,
                    {"clip_patches": patches, "clip_global": globals_},
                ),
                extra or cider_scorer(0.25),
            ),
        ),
        recipe=config.pcmnet,
        training=config.training,
        device=config.experiment.device,
        image_patches=patches,
        image_global=globals_,
        input_ids=mapped("input_ids", inputs),
        target_ids=mapped("target_ids", targets),
        loss_weights=np.ones(PAIRS),
        model_config=PcmnetModelConfig(vocab_size=40, encoder_layers=1, decoder_layers=1),
        vocabulary=None,
        tags=torch.nn.functional.normalize(torch.randn(20, 512), dim=1),
        heads={
            "clip_ln_weight": np.ones(768, np.float32),
            "clip_ln_bias": np.zeros(768, np.float32),
            "clip_projection": (rng.standard_normal((768, 512)) / 28).astype(np.float32),
        },
    )


def tiny_cpu_config(**training_fields) -> Config:
    """The default profile with a CPU fit of seed 3 (precision "fp32")."""
    config = Config()
    training = dataclasses.replace(
        config.training,
        seeds=(3,),
        precision="fp32",
        **training_fields,
    )
    # a CPU run without a protocol record
    experiment = dataclasses.replace(config.experiment, device="cpu", smoke=True)
    return dataclasses.replace(config, experiment=experiment, training=training)


def fake_decode(model, *, image_ids, **_):
    return [
        {
            "image_id": image,
            "caption": "a dog",
            "token_ids": [1, 0],
            "log_probability": -1.0,
            "eos_reached": True,
        }
        for image in image_ids
    ]
