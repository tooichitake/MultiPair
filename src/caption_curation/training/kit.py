"""What every captioner's fits are made of, and the identity of a fit.

A ``FitKit`` is what ``training.loop.train`` reads for one arm: its pairs, its step budget, the
benchmarks decoded after every window (the source's own first), the trainer to build, the batches
to train on and the decode of a window. Each captioner has its own kit (``PcmnetKit``,
``ViecapKit``); the loop knows no captioner and no run directory.

The identity of a fit is what a checkpoint must have been trained on: the digest of the pairs, the
step budget, the recipe hash (``recipe_hash``) and whatever else the captioner adds. A difference
never stops a resume, it only warns.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from ..config import to_dict
from ..config.captioner import CaptionerRecipe
from ..data.pairs import Pairs
from ..utils.io import hash_json
from .budget import FixedStepBudget

if TYPE_CHECKING:
    from .trainer_base import Trainer
    from .windows import WindowBenchmark


class BatchSource(Protocol):
    """The device batches of one fit, window by window."""

    def window(
        self, positions: np.ndarray, *, window: int, first_batch: int, device: torch.device
    ) -> Iterator[Mapping[str, Tensor]]:
        """The batches of window ``window`` (0-based) from batch ``first_batch`` on; ``positions``
        is the window's data order (indices into the pairs). The generator closes what it opened
        for the window in a ``finally``, so closing it early releases everything."""
        ...


class FitKit(Protocol):
    """What one arm's fits are made of."""

    captioner: str
    method: str
    pairs: Pairs
    budget: FixedStepBudget
    benchmarks: tuple[WindowBenchmark, ...]  # every benchmark of the profile, the own one first

    def identity(self, seed: int) -> dict[str, str]:
        """What a checkpoint of the fit with ``seed`` must have been trained on."""
        ...

    def build_trainer(self, seed: int, identity: Mapping[str, str]) -> Trainer:
        """A fresh trainer (the loop has called ``set_seed(seed)`` just before)."""
        ...

    def open_batches(self, seed: int) -> AbstractContextManager[BatchSource]:
        """The batch source of the fit, open for the whole fit."""
        ...

    def decode(self, model: nn.Module, benchmark: WindowBenchmark) -> list[dict]:
        """One row per image in image-ID order: image_id, caption, token_ids, log_probability,
        eos_reached."""
        ...


def pairs_digest(pairs: Pairs, *weights: np.ndarray) -> str:
    """The digest of what a fit trains on: the caption and image row of every pair, then any
    per-pair weight columns."""
    digest = hashlib.sha256()
    for column in (pairs.caption_row, pairs.image_row, *weights):
        digest.update(np.ascontiguousarray(column).tobytes())
    return digest.hexdigest()


def fit_identity(
    pairs: Pairs,
    budget: FixedStepBudget,
    recipe: CaptionerRecipe,
    *,
    captioner: str,
    seed: int,
    precision: str,
    weights: Sequence[np.ndarray] = (),
    **inputs: str,
) -> dict[str, str]:
    """What the checkpoints of a fit were trained on, compared when one is loaded: the digest of
    the pairs (and ``weights``, per-pair columns), the hash of the budget, the captioner's own
    ``inputs`` (name and digest) and the hash of the recipe."""
    return {
        "pairs": pairs_digest(pairs, *weights),
        "budget": hash_json(budget.to_dict()),
        **inputs,
        "recipe": recipe_hash(recipe, captioner=captioner, seed=seed, precision=precision),
    }


def recipe_hash(recipe: CaptionerRecipe, *, captioner: str, seed: int, precision: str) -> str:
    """The hash of what decides the weights of a fit: the captioner, the seed, the precision and
    every field of its recipe section that is not named in ``recipe.outside_identity`` (decoding
    and reading settings). A new field of a recipe enters the hash unless it is listed there."""
    fields = {
        field.name: getattr(recipe, field.name)
        for field in dataclasses.fields(recipe)
        if field.name not in recipe.outside_identity
    }
    return hash_json(
        {
            "captioner": captioner,
            "seed": seed,
            "precision": precision,
            "recipe": to_dict(fields),
        }
    )
