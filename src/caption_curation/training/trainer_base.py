"""What the trainer of any captioner has in common: the step bookkeeping, the complete checkpoint
and its SHA-256, the identity of the inputs.

A trainer owns one model, its optimizer and its schedule. The captioner supplies the optimizer
step (``train_step``), the model's part of a checkpoint (``model_record``, ``restore_model``) and,
when it keeps one, its own extra state (``extra_state``, ``restore_extra``); everything else is
here, once:

* The bookkeeping of a step: the fixed budget is refused past its last step, a step that failed
  midway leaves the trainer unusable (restore the last checkpoint), and the step, the sample
  cursor and the physical time are counted.
* A checkpoint (``save``) holds everything needed to continue bit for bit: the model's record,
  the optimizer, the schedule, every random generator, the step and the consumed-sample cursor.
  Its SHA-256 is computed while it is written and stored in a sidecar; loading checks it (a
  mismatch is corruption and stops). The captioner, the seed, the budget and the precision must
  match (a mismatch stops); the identity fields (pairs digest, recipe) only warn when they differ.
* A weights file (``save_weights``) holds the model's record alone, with the window and step it
  was written at: what a finished window keeps. It is not a state and ``load`` refuses it.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import LRScheduler

from ..config import PRECISIONS
from ..data.prefetch import map_tensors
from ..utils.integrity import require, warn_if_differs
from ..utils.io import read_json
from ..utils.rng import restore_rng, rng_state
from .checkpoints import SCHEMA, STATE, WEIGHTS, read_checkpoint, sidecar_of, write_checkpoint


def to_cpu(value: Any) -> Any:
    """A detached CPU copy of every tensor of a (nested) state."""
    return map_tensors(value, lambda _, tensor: tensor.detach().to("cpu", copy=True))


@dataclass(frozen=True)
class StepEvent:
    """What one optimizer step reports; ``record()`` is the row of ``step_events.jsonl`` before
    the loop adds the window and the loader wait."""

    step: int  # steps taken including this one
    cursor: int  # samples consumed including this step's batch
    loss: float
    learning_rate: float  # the rate this step used
    gradient_norm: float  # global L2 norm before any clipping
    step_seconds: float

    def record(self) -> dict[str, float | int]:
        return asdict(self)


class Trainer(ABC):
    """A model with its optimizer and schedule, trained for a fixed number of optimizer steps."""

    captioner: ClassVar[str]  # "pcmnet" | "viecap"; written into every checkpoint and checked

    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: LRScheduler

    def __init__(
        self,
        model: nn.Module,
        *,
        seed: int,
        total_steps: int,
        precision: str,
        identity: Mapping[str, str] | None,
    ) -> None:
        """The model and the fit's identity; the subclass builds ``optimizer`` and ``scheduler``."""
        require(
            precision in PRECISIONS,
            f"Unknown training precision {precision}",
            repair=f"Use one of {PRECISIONS}",
        )
        self.model = model
        self.seed, self.total_steps, self.precision = seed, total_steps, precision
        self.identity = dict(identity or {})
        self.step = 0  # optimizer steps taken
        self.cursor = 0  # samples consumed
        self.physical_steps = 0  # steps taken in this and earlier processes
        self.physical_seconds = 0.0  # their time
        self._in_step = False

    # ---- optimization ---------------------------------------------------------------------------

    @abstractmethod
    def train_step(self, batch: Mapping[str, Tensor]) -> StepEvent:
        """One optimizer step on a device batch. A step that fails midway leaves the trainer
        unusable: restore the last checkpoint. The subclass brackets its arithmetic with
        ``_begin_step`` and ``_end_step``."""

    def _begin_step(self) -> float:
        """Refuse a step past the budget or after a failed one; returns the start time."""
        if self.step >= self.total_steps:
            raise RuntimeError("The fixed optimizer budget is already complete")
        if self._in_step:
            raise RuntimeError("A previous step failed midway; restore the last checkpoint")
        self._in_step = True
        return time.perf_counter()

    def _end_step(
        self,
        samples: int,
        started: float,
        *,
        loss: float,
        learning_rate: float,
        gradient_norm: float,
    ) -> StepEvent:
        """Count the finished step (``samples`` in its batch) and report it."""
        self.step += 1
        self.physical_steps += 1
        self.cursor += samples
        seconds = time.perf_counter() - started
        self.physical_seconds += seconds
        self._in_step = False
        return StepEvent(self.step, self.cursor, loss, learning_rate, gradient_norm, seconds)

    # ---- the captioner's part of a checkpoint ---------------------------------------------------

    @abstractmethod
    def model_record(self) -> dict:
        """The model's keys of a checkpoint payload (CPU copies), e.g. its configuration and
        weights."""

    @abstractmethod
    def restore_model(self, state: Mapping) -> None:
        """Check that ``state`` was written for a model of this configuration and load its
        weights."""

    def extra_state(self) -> dict:
        """The captioner's own payload keys beside the model's (none by default)."""
        return {}

    def restore_extra(self, state: Mapping) -> None:
        """Restore what ``extra_state`` wrote (nothing by default)."""
        del state

    # ---- checkpoints ----------------------------------------------------------------------------

    def save(self, path: Path, *, extra: Mapping | None = None) -> dict:
        """Write a complete checkpoint atomically with its SHA-256 sidecar (``<path>.json``)."""
        require(
            not self._in_step,
            "Refusing to save a partial optimizer step",
            repair="Restore the last checkpoint",
        )
        payload = {
            "schema": SCHEMA,
            "captioner": self.captioner,
            "kind": STATE,
            **self.model_record(),
            "optimizer": to_cpu(self.optimizer.state_dict()),
            "scheduler": self.scheduler.state_dict(),
            "rng": rng_state(),
            "step": self.step,
            "cursor": self.cursor,
            "total_steps": self.total_steps,
            "seed": self.seed,
            "precision": self.precision,
            "identity": self.identity,
            **self.extra_state(),
            "physical_steps": self.physical_steps,
            "physical_seconds": self.physical_seconds,
            "extra": dict(extra or {}),
        }
        bookkeeping = {
            "step": self.step,
            "cursor": self.cursor,
            "total_steps": self.total_steps,
            "seed": self.seed,
            "identity": self.identity,
            "extra": payload["extra"],
        }
        return write_checkpoint(Path(path), payload, bookkeeping)

    def save_weights(self, path: Path, *, window: int) -> dict:
        """Write the model's weights alone (what ``model_record`` holds) as the end of window
        ``window`` (1-based), atomically with its SHA-256 sidecar. A model is rebuilt from it
        without any of the optimizer state."""
        require(
            not self._in_step,
            "Refusing to save the weights of a partial optimizer step",
            repair="Restore the last checkpoint",
        )
        payload = {
            "schema": SCHEMA,
            "captioner": self.captioner,
            "kind": WEIGHTS,
            **self.model_record(),
            "window": window,
            "step": self.step,
            "seed": self.seed,
            "precision": self.precision,
        }
        bookkeeping = {"window": window, "step": self.step, "seed": self.seed}
        return write_checkpoint(Path(path), payload, bookkeeping)

    def load(self, path: Path) -> dict:
        """Restore a complete checkpoint written by ``save`` after checking its SHA-256."""
        path = Path(path)
        sidecar = read_json(sidecar_of(path))
        state = read_checkpoint(
            path,
            sidecar["sha256"],
            what=f"{path} does not match the SHA-256 in its sidecar (corrupt checkpoint)",
            repair="Resume from an earlier checkpoint or retrain the window",
        )
        require(
            state.get("schema") == SCHEMA,
            f"{path} has checkpoint schema {state.get('schema')}, this code reads schema {SCHEMA}",
            repair="A fit started by earlier code cannot be resumed: train it again in a new "
            "directory",
        )
        require(
            state.get("kind") == STATE,
            f"{path} is a {state.get('kind')} file, not a resumable training state",
            repair="Resume from the checkpoint latest.json names",
        )
        require(
            state["captioner"] == self.captioner,
            f"{path} belongs to the captioner {state['captioner']!r}, this fit trains "
            f"{self.captioner!r}",
            repair="Use a checkpoint of this fit",
        )
        require(
            state["seed"] == self.seed and state["step"] <= self.total_steps,
            f"{path} has another seed or a longer budget",
            repair="Use a checkpoint of this fit",
        )
        stored_precision = state["precision"]
        require(
            stored_precision == self.precision,
            f"{path} was trained with precision {stored_precision!r}, this fit uses "
            f"{self.precision!r}",
            repair=f'Set [training] precision = "{stored_precision}" to continue this fit, or '
            "start it in a new directory with the other precision",
        )
        for key in sorted(set(state["identity"]) | set(self.identity)):
            warn_if_differs(
                "training_input",
                state["identity"].get(key),
                self.identity.get(key),
                message=f"Checkpoint input identity {key!r} differs from the current fit",
                key=key,
            )
        self.restore_model(state)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
        self.step, self.cursor = state["step"], state["cursor"]
        self.restore_extra(state)
        self.physical_steps, self.physical_seconds = (
            state["physical_steps"],
            state["physical_seconds"],
        )
        self._in_step = False
        return sidecar
