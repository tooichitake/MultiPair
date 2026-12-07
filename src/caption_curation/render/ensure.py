"""``ensure_renders``: draw the renders a stage needs and the bank lacks, nothing else.

A stage asks for the renders of some caption rows (stage 03: the pilot; stage 04: the selected
captions). The rows the bank covers are not touched (the COCO bank covers every row, so nothing is
drawn, no model is loaded and nothing is written), the others are drawn in chunks of at most
``chunk_size``, and a chunk reaches the bank only when its pictures, their ledger and their
feature rows are complete (``RenderBank.append``, ``ids.json`` last). A restart repeats at most the
chunk it was in: its generation ledger is found again by the digest of its requests and the
settings, resumes at slot granularity and gives the same pictures (same request, same seed).

A slot that fails is charged and never retried silently: the chunk commits its other pictures and
the call ends with ``RenderError`` listing the rows; asking again draws them anew in a fresh ledger.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..generation.recipes import GenerationExecutionOptions, GenerationSettings
from ..generation.request import validate_requests
from ..utils import env
from ..utils.integrity import ordered_strings_sha256, require
from ..utils.io import hash_json
from .bank import DRAWING, RenderBank
from .draw import GenerateFn, render_request, render_seed
from .encode import EncodeFn

# Disk written per render: the JPEG (about 103 KB; 99 GB for the 542,401 COCO renders with their
# features) plus the float16 CLIP maps and float32 SigLIP vector (79,360 bytes).
PICTURE_BYTES = 183_000


class RenderError(RuntimeError):
    """Some requested renders failed (``rows``); the others are in the bank."""

    def __init__(self, message: str, rows: tuple[int, ...]) -> None:
        super().__init__(message)
        self.rows = rows


@dataclass(frozen=True)
class EnsureReport:
    """What a call did. ``drawn`` is the number of renders it added to the bank, ``seconds`` the
    wall time of the whole call (model load, drawing, encoding and committing), ``device`` the GPU
    that drew them (``none`` when the bank already held every row) and ``images_per_second``
    ``drawn`` over ``seconds``, so over the whole call including the model load (None when
    nothing was drawn)."""

    requested: int  # distinct caption rows asked for
    covered: int  # of them already in the bank
    drawn: int
    failed: tuple[int, ...]
    chunks: tuple[str, ...]  # the generation ledgers it used, under ``drawing/``
    seconds: float
    device: str
    images_per_second: float | None


def ensure_renders(
    bank: RenderBank,
    caption_rows: Sequence[int] | np.ndarray,
    caption_ids: Sequence[str],
    caption_texts: Sequence[str],
    *,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    generate: GenerateFn,
    encode: EncodeFn,
    root: Path,
    chunk_size: int = 10_000,
    min_free_bytes: int = 0,
    backing_mount: str = "auto",
) -> EnsureReport:
    """Make sure the bank holds a render of every row in ``caption_rows``.

    ``caption_ids`` and ``caption_texts`` are the source's captions by row. ``generate`` and
    ``encode`` do the GPU work (``draw.runner_generate``, ``encode.picture_encoder``); they are
    called only when a row is missing. ``min_free_bytes > 0`` checks the disk reserve before every
    chunk.
    """
    started = time.perf_counter()
    bank.refresh()  # an object that read the bank earlier may be stale: look at the disk now
    if len(caption_ids) != len(caption_texts):
        raise ValueError("caption_ids and caption_texts list different numbers of captions")
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    distinct, present, todo = _missing_rows(bank, caption_rows, caption_ids)
    if not len(todo):
        seconds = time.perf_counter() - started
        return EnsureReport(len(distinct), len(present), 0, (), (), seconds, "none", None)

    settings = execution.effective_settings(settings)
    identity = hash_json(
        {"settings": asdict(settings), "pixel_execution": execution.pixel_identity(settings)}
    )
    quantized = execution.quantized()
    bank.directory.mkdir(parents=True, exist_ok=True)
    bank.record_generator(
        {
            "model_id": settings.model_id,
            "revision": settings.model_revision,
            "transformer": None if quantized is None else quantized._asdict(),
            "size": f"{settings.width}x{settings.height}",
            "format": "JPEG quality 95",
            "settings_sha256": identity,
        }
    )
    failed: list[int] = []
    ledgers: list[str] = []
    drawn = 0
    for start in range(0, len(todo), chunk_size):
        name, done = _draw_chunk(
            bank,
            todo[start : start + chunk_size],
            caption_ids,
            caption_texts,
            identity=identity,
            generate=generate,
            min_free_bytes=min_free_bytes,
            backing_mount=backing_mount,
        )
        ledgers.append(name)
        failed.extend(int(r) for r, row in done if row["status"] != "complete")
        done = [(r, row) for r, row in done if row["status"] == "complete"]
        if done:
            _commit(bank, done, caption_ids, caption_texts, settings, encode, root)
            drawn += len(done)
    seconds = time.perf_counter() - started
    report = EnsureReport(
        len(distinct),
        len(present),
        drawn,
        tuple(failed),
        tuple(ledgers),
        seconds,
        env.device_name(settings.device),
        drawn / seconds if drawn else None,
    )
    if failed:
        raise RenderError(
            f"{len(failed)} renders failed (charged, not retried): rows {failed[:10]}"
            f"{' ...' if len(failed) > 10 else ''}; ask again to draw them in a fresh ledger",
            tuple(failed),
        )
    return report


def _missing_rows(
    bank: RenderBank, caption_rows: Sequence[int] | np.ndarray, caption_ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct requested rows in first-asked order, those the bank covers (checked against
    the source's caption ids) and the sorted rows it lacks."""
    wanted = np.asarray(caption_rows, dtype=np.int64)
    if len(wanted) and (wanted.min() < 0 or wanted.max() >= len(caption_ids)):
        raise ValueError(f"caption rows must lie in [0, {len(caption_ids)})")
    _, first = np.unique(wanted, return_index=True)
    distinct = wanted[np.sort(first)]
    present = distinct[bank.covered(distinct)]
    if len(present):
        stored = bank.caption_ids(present)
        require(
            np.array_equal(stored, np.asarray(caption_ids)[present]),
            f"The render bank {bank.directory} was drawn for other captions than this source's: "
            "a covered row has another caption id",
            repair="Use the render bank of this source, or restore the captions table it was "
            "drawn for",
        )
    return distinct, present, np.sort(bank.missing(distinct))


def _draw_chunk(
    bank: RenderBank,
    rows: np.ndarray,
    caption_ids: Sequence[str],
    caption_texts: Sequence[str],
    *,
    identity: str,
    generate: GenerateFn,
    min_free_bytes: int,
    backing_mount: str,
) -> tuple[str, list[tuple[np.int64, dict]]]:
    """Draw one chunk into its generation ledger; return the ledger name and, for every row, its
    slot record (complete or failed)."""
    requests = [render_request(int(r), caption_ids[r], caption_texts[r]) for r in rows]
    validate_requests(tuple(requests))
    if min_free_bytes > 0:
        env.require_disk(
            bank.directory,
            reserve_bytes=min_free_bytes,
            expected_write_bytes=len(rows) * PICTURE_BYTES,
            backing_mount=backing_mount,
        )
    digest = hash_json(
        {"identity": identity, "keys": ordered_strings_sha256(r.key for r in requests)}
    )
    name = f"chunk_{len(bank.chunks()):04d}-{digest[:12]}"
    issued = generate(requests, bank.directory / DRAWING / name)
    by_key = {row["key"]: row for row in issued}
    absent = [request.key for request in requests if request.key not in by_key]
    if absent:
        raise RuntimeError(f"{name}: {len(absent)} requests have no slot record ({absent[:3]})")
    return name, [(r, by_key[q.key]) for r, q in zip(rows, requests, strict=True)]


def _commit(
    bank: RenderBank,
    done: list[tuple[np.int64, dict]],
    caption_ids: Sequence[str],
    caption_texts: Sequence[str],
    settings: GenerationSettings,
    encode: EncodeFn,
    root: Path,
) -> None:
    """Encode the finished pictures of one chunk and append them to the bank."""
    for row, issued in done:
        require(
            issued["seed"] == render_seed(settings, caption_ids[row], caption_texts[row])
            and issued["caption_id"] == caption_ids[row],
            f"The slot of caption row {int(row)} was drawn under another seed or caption",
            repair="Draw into a new ledger: the generation ledger does not belong to this request",
        )
    paths = [env.resolve(root, issued["path"]) for _, issued in done]
    sha256 = [str(issued["sha256"]) for _, issued in done]
    files = encode(paths, sha256)
    columns = {
        "caption_row": np.asarray([r for r, _ in done], dtype=np.int64),
        "caption_id": np.asarray([issued["caption_id"] for _, issued in done]),
        "image_id": np.asarray([issued["image_id"] for _, issued in done]),
        "sha256": np.asarray(sha256),
        "seed": np.asarray([issued["seed"] for _, issued in done], dtype=np.int64),
        "prompt_tokens": np.asarray(
            [issued.get("prompt_tokens", 0) for _, issued in done], dtype=np.int16
        ),
        "prompt_truncated": np.asarray(
            [bool(issued.get("prompt_truncated", False)) for _, issued in done], dtype=bool
        ),
        "width": np.asarray([issued["width"] for _, issued in done], dtype=np.int16),
        "height": np.asarray([issued["height"] for _, issued in done], dtype=np.int16),
    }
    bank.append(columns, files, paths)
