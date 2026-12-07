"""Checkpoint files of a fit: writing, reading, the pointers.

A checkpoint ``<name>.pt`` is immutable and has a sidecar ``<name>.pt.json`` that holds its SHA-256
(computed while the file is written) and the bookkeeping fields of the payload. A fit keeps two
kinds of file:

* the full training state, ``checkpoints/step-XXXXXXX.pt``: the one the fit resumes from, named by
  ``latest.json``; each commit deletes the one before, and a completed fit deletes it (a completed
  fit is never resumed);
* the weights alone, ``checkpoints/window-NN.weights.pt``: the window with the highest CIDEr on
  the source's own benchmark (``best.json``, ties keep the earlier window) and the last window
  (``last.json``). Nothing else reads a checkpoint: the other benchmarks are read from the
  predictions every window stores. A completed fit holds these two files and no other
  (``release_states`` removes what a kill left behind).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import torch

from ..utils.integrity import require, sha256_bytes
from ..utils.io import atomic_write, read_json, write_json

if TYPE_CHECKING:
    from .trainer_base import Trainer

# Version of both kinds of file: the payload names its kind ("state" or "weights").
SCHEMA = 5
STATE, WEIGHTS = "state", "weights"  # the ``kind`` of a payload


class _HashingWriter(io.RawIOBase):
    """A write-only stream that hashes everything passing through it."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def writable(self) -> bool:
        return True

    def write(self, data: bytes | memoryview) -> int:
        view = memoryview(data)
        self.digest.update(view)
        self.size += len(view)
        return self.stream.write(view)


def write_checkpoint(
    path: Path, payload: Mapping[str, Any], bookkeeping: Mapping[str, Any]
) -> dict:
    """Publish ``payload`` as the immutable checkpoint ``path`` with its sidecar; returns the
    sidecar: the SHA-256 and size of the file as written, then ``bookkeeping`` (the fields of the
    payload a reader wants without opening the file)."""
    require(
        not path.exists(),
        f"{path} already exists",
        repair="Checkpoints are immutable; use a new name",
    )
    writer: _HashingWriter | None = None

    def write(stream: BinaryIO) -> None:
        nonlocal writer
        writer = _HashingWriter(stream)
        torch.save(payload, writer)

    atomic_write(path, write, overwrite=False, drop_cache=True)
    sidecar = {
        "schema": SCHEMA,
        "sha256": writer.digest.hexdigest(),
        "bytes": writer.size,
        **bookkeeping,
    }
    write_json(sidecar_of(path), sidecar)
    return sidecar


def read_checkpoint(path: Path, sha256: str, *, what: str, repair: str) -> dict[str, Any]:
    """The payload of the checkpoint ``path`` on the CPU, after checking its SHA-256.

    The file is read once: hashed, then deserialized from memory. A mismatch is corruption and
    raises ``IntegrityError`` with the message ``what`` and the hint ``repair``.
    """
    data = path.read_bytes()
    require(sha256_bytes(data) == sha256, what, repair=repair)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def sidecar_of(path: Path) -> Path:
    """The ``.json`` file beside a checkpoint: its SHA-256 and bookkeeping."""
    return path.with_suffix(path.suffix + ".json")


def _existing_sidecar(path: Path) -> dict | None:
    """The sidecar of a complete file an earlier visit left behind, or None. A file published
    without its sidecar (killed between the two) is deleted: it is written again."""
    sidecar = sidecar_of(path)
    if path.exists() and not sidecar.is_file():
        path.unlink()
    return read_json(sidecar) if sidecar.is_file() else None


def state_path(directory: Path, step: int) -> Path:
    return directory / "checkpoints" / f"step-{step:07d}.pt"


def weights_path(directory: Path, window: int) -> Path:
    return directory / "checkpoints" / f"window-{window:02d}.weights.pt"


def commit_checkpoint(trainer: Trainer, directory: Path, *, window: int) -> dict:
    """Save the trainer's state as ``checkpoints/step-XXXXXXX.pt`` and move ``latest.json`` to it;
    the previous state is deleted.

    Reached again after a kill, the saved file is reused (its state is the same bit for bit) and
    only the pointer may be missing. Returns the sidecar.
    """
    path = state_path(directory, trainer.step)
    sidecar = _existing_sidecar(path) or trainer.save(path, extra={"window": window})
    pointer = {
        "path": path.relative_to(directory).as_posix(),
        "step": trainer.step,
        "sha256": sidecar["sha256"],
    }
    previous = (
        read_json(directory / "latest.json") if (directory / "latest.json").is_file() else None
    )
    write_json(directory / "latest.json", pointer)
    if previous is not None and directory / previous["path"] != path:
        _remove(directory / previous["path"])
    return sidecar


def _remove(path: Path) -> None:
    path.unlink(missing_ok=True)
    sidecar_of(path).unlink(missing_ok=True)


def _write_weights(trainer: Trainer, directory: Path, window: int) -> dict:
    """The weights file of ``window`` with its sidecar; a complete file of an earlier visit (a kill
    after it, before its pointer) is reused, an orphan without sidecar is written again."""
    path = weights_path(directory, window)
    return _existing_sidecar(path) or trainer.save_weights(path, window=window)


def _pointer(directory: Path, benchmark: str, row: Mapping[str, Any], sidecar: Mapping) -> dict:
    """The record ``best.json`` and ``last.json`` hold: the window, the benchmark's CIDEr in it and
    the weights file with its SHA-256."""
    return {
        "benchmark": benchmark,
        "window": row["window"],
        "step": row["step"],
        "CIDEr": row["CIDEr"][benchmark],
        "path": weights_path(directory, row["window"]).relative_to(directory).as_posix(),
        "sha256": sidecar["sha256"],
    }


def update_best(
    directory: Path, best: dict | None, trainer: Trainer, row: Mapping[str, Any], benchmark: str
) -> dict:
    """``best.json``: the window with the highest CIDEr on ``benchmark`` so far (ties keep the
    earlier window). When ``row`` is the new best, its weights are written first, then the pointer,
    then the weights of the old best are deleted; ``trainer`` must be at the window's step. A window
    that does not beat ``best`` changes nothing, so a fit resumed in a later window may pass the
    windows it already finished again."""
    if best is not None and not row["CIDEr"][benchmark] > best["CIDEr"]:
        return best
    require(
        trainer.step == row["step"],
        f"The weights of window {row['window']} are due at step {row['step']}, the trainer is at "
        f"step {trainer.step}",
        repair="Resume the fit from its latest checkpoint; the weights of a window are written "
        "before the next optimizer step",
    )
    sidecar = _write_weights(trainer, directory, row["window"])
    new = _pointer(directory, benchmark, row, sidecar)
    write_json(directory / "best.json", new)
    if best is not None and best["path"] != new["path"]:
        _remove(directory / best["path"])
    return new


def finish_checkpoints(
    directory: Path, trainer: Trainer, row: Mapping[str, Any], benchmark: str
) -> dict:
    """``last.json``: the weights of the last window (the file of the best window when that is the
    last one); returns the record. The full states are deleted afterwards by ``release_states``,
    once ``job.json`` is written."""
    require(
        trainer.step == row["step"],
        f"The weights of the last window are due at step {row['step']}, the trainer is at step "
        f"{trainer.step}",
        repair="Resume the fit from its latest checkpoint",
    )
    sidecar = _write_weights(trainer, directory, row["window"])
    last = _pointer(directory, benchmark, row, sidecar)
    write_json(directory / "last.json", last)
    return last


def has_states(directory: Path) -> bool:
    """Whether a full training state or ``latest.json`` is left in a fit directory (a completed fit
    has none; a kill between ``job.json`` and ``release_states`` leaves them)."""
    return (directory / "latest.json").exists() or any((directory / "checkpoints").glob("step-*"))


def release_states(directory: Path) -> None:
    """Make a completed fit's directory hold what a completed fit keeps: the weights of its best
    and last window (named by ``best.json`` and ``last.json``) and nothing else. Every full
    training state, every weights file no pointer names (a kill between ``best.json`` and the
    deletion of the old best leaves one) and ``latest.json`` are deleted, ``latest.json`` last, so
    that a kill in between is still found by ``has_states``. Safe to repeat."""
    pointers = [directory / name for name in ("best.json", "last.json")]
    require(
        all(pointer.is_file() for pointer in pointers),
        f"{directory} has no best.json and last.json: its weights are not those of a completed fit",
        repair="Release the states only of a fit whose last window is written",
    )
    named = {Path(read_json(pointer)["path"]).name for pointer in pointers}
    kept = named | {f"{name}.json" for name in named}
    for path in (directory / "checkpoints").glob("*"):
        stale_weights = path.name.startswith("window-") and path.name not in kept
        if path.name.startswith("step-") or stale_weights:
            path.unlink()
    (directory / "latest.json").unlink(missing_ok=True)
