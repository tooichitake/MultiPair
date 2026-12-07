"""Macros of the object recall, the setup (the settings of the method and the recipe) and the
numbers of an earlier revision.

The settings are cells of ``hyperparameters.csv`` (the resolved configuration of the profiles); the
numbers of an earlier revision are cells of ``history.csv`` and the published ones of
``literature.csv``.
"""

from __future__ import annotations

from .macro_kit import (
    F0,
    F1,
    PCT0,
    PCT1,
    PCT3,
    cited,
    record,
    remembered,
)
from .numbers import Format, Macro

POINTS1 = Format(1, scale=100)


def _settings() -> list[Macro]:
    """The method's and the recipe's settings as the profiles resolved them."""

    def setting(name: str, fmt: Format, section: str, key: str, profile="coco", captioner="pcmnet"):
        return record(
            name,
            fmt,
            "hyperparameters",
            "value",
            profile=profile,
            captioner=captioner,
            section=section,
            key=key,
        )

    return [
        setting("syncForwardK", F0, "sync", "forward_k"),
        setting("syncReverseK", F0, "sync", "reverse_k"),
        setting("syncKeepRatio", PCT0, "sync", "keep_ratio"),
        setting("pilotSize", F0, "selection", "pilot_size"),
        setting("numClusters", F0, "selection", "num_clusters"),
        setting("rescueShare", PCT1, "selection", "poor_match_share"),
        setting("rescuePoolShare", PCT1, "selection", "poor_match_pool_share"),
        setting("sdSteps", F0, "sd_pool", "num_inference_steps", profile="cc3m"),
        setting("sdGuidance", F1, "sd_pool", "guidance_scale", profile="cc3m"),
        setting("batchSize", F0, "pcmnet", "batch_size"),
        setting("warmupSteps", F0, "pcmnet", "warmup_steps"),
        setting("windows", F0, "training", "windows"),
        setting("auditSamplePairs", F0, "audit", "sample_pairs"),
        record(
            "seedCount",
            F0,
            "hyperparameters",
            "value",
            profile="coco",
            captioner="pcmnet",
            section="derived",
            key="seed_count",
        ),
        record(
            "totalSteps",
            F0,
            "hyperparameters",
            "value",
            profile="coco",
            captioner="pcmnet",
            section="derived",
            key="total_steps",
        ),
        cited(
            "citedPcmnetBatch",
            F0,
            table="text",
            label="PCM-Net",
            setting="recipe",
            metric="batch_size",
        ),
    ]


def _history() -> list[Macro]:
    """Numbers an earlier revision measured and this one does not redo: the designs it considered
    and facts about the released SynC code (none is a reading of a checkpoint)."""
    counts = (
        ("candidatesConsidered", F0, "candidatesConsidered"),
        ("syncParitySameImage", PCT3, "syncParitySameImage"),
        ("syncParityRetained", F0, "syncParityRetained"),
        ("syncParityCosine", Format(8), "syncParityCosine"),
    )
    return [remembered(name, fmt, key) for name, fmt, key in counts]


MACROS = [*_settings(), *_history()]
