"""The recipe every captioner has (``CaptionerRecipe``).

A captioner is a ``Config`` section named like it (``[pcmnet]``, ``[viecap]``): its optimizer step
(batch size, warm-up, Adam), its beam search and the settings of its own network and data. The
profile's ``[training] captioner`` names the section a stage reads (``Config.captioner_recipe``);
``[training]`` itself holds only what is common to every captioner (arms, seeds, windows,
precision, concurrency).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class CaptionerRecipe:
    """The eight keys every captioner's fits and decodes read: ``batch_size`` (samples per optimizer
    step), ``warmup_steps`` (steps of the learning-rate warm-up), ``adam_beta1``, ``adam_beta2``
    and ``adam_epsilon`` (the optimizer), ``beam_size`` (beams of the decode), ``max_length``
    (tokens of the longest decoded caption) and ``decode_batch_size`` (images per decode batch).
    A subclass sets the defaults of its own paper's recipe (a default here would be nobody's) and
    adds the keys of its network.

    ``outside_identity`` names the fields that do not decide the weights (how a finished model is
    decoded, how the batches are read): they stay out of the recipe hash of a fit
    (``training.kit.recipe_hash``), every other field enters it."""

    batch_size: int
    warmup_steps: int
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    beam_size: int
    max_length: int
    decode_batch_size: int

    outside_identity: ClassVar[tuple[str, ...]] = ("beam_size", "max_length", "decode_batch_size")
    title: ClassVar[str]  # the captioner's name in tables and figures

    def __post_init__(self) -> None:
        for name in ("batch_size", "beam_size", "max_length", "decode_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"[{self.section}] {name} must be at least 1")
        if self.warmup_steps < 0:
            raise ValueError(f"[{self.section}] warmup_steps must not be negative")

    @property
    def section(self) -> str:
        """The name of the configuration section of this captioner."""
        return type(self).__name__.removesuffix("Config").lower()

    def check_benchmarks(self, benchmarks: Sequence[str]) -> None:
        """Raise ``ValueError`` when a benchmark the profile decodes has no setting of this
        captioner (the default: every benchmark is decoded the same way)."""

    def pinned_snapshots(self) -> tuple[tuple[str, str, str], ...]:
        """The model snapshots this captioner loads besides the project's own: (name, repository,
        revision) rows for ``pinned_models``."""
        return ()
