"""The writing side of the render bank: appending a chunk and recording the generator.

Functions over a ``RenderBank`` (``bank.py`` holds the layout, the reading, the checks and the
views); ``RenderBank.append`` and ``RenderBank.record_generator`` delegate here, importing this
module when called because it needs the layout constants of ``bank.py``.
"""

from __future__ import annotations

import fcntl
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..data.feature_store import FEATURE_MAP_DTYPE, IMAGE_ARRAYS
from ..utils.integrity import require, sha256_file, warn_if_differs
from ..utils.io import link_or_copy, read_json, save_npz, write_json
from .bank import (
    ARRAYS,
    BASE_TABLE,
    CHUNKS,
    COLUMN_MEANING,
    COLUMNS,
    COMMIT,
    DICTIONARY,
    DRAWING,
    IMAGES,
    LAYOUT,
    MANIFEST,
    SIGLIP_DTYPE,
    WRITER_LOCK,
)

if TYPE_CHECKING:
    from .bank import RenderBank


def record_generator(bank: RenderBank, generator: Mapping[str, object]) -> None:
    """The generator of the appended renders (``model_id``, ``revision``, ...), written once; a
    bank drawn by another model or revision only warns."""
    path = bank.directory / MANIFEST
    if path.is_file():
        known = read_json(path).get("generator", {})
        for key in ("model_id", "revision"):
            warn_if_differs(
                "render_bank_generator",
                known.get(key),
                generator.get(key),
                message=f"The renders of {bank.directory} were drawn with another {key}",
            )
        return
    bank.directory.mkdir(parents=True, exist_ok=True)
    write_json(path, {"layout": LAYOUT, "generator": dict(generator)})
    dictionary = bank.directory / DICTIONARY
    if not dictionary.is_file():
        write_json(
            dictionary,
            {
                "layout": LAYOUT,
                "chunks/chunk_NNNN/renders.npz": COLUMN_MEANING,
                "chunks/chunk_NNNN/ids.json": "caption rows of the chunk; written last: a "
                "chunk without it does not exist",
                "chunks/chunk_NNNN/<array>.npy": "feature rows of the chunk, row i is the "
                "render of ids.json caption_rows[i]: clip_patches [49, 768] float16, "
                "clip_global [512] float16, siglip_image [768] float32",
                f"{IMAGES}/<caption_row // 10000>/<caption_row>.jpg": "the render (512 x 512 "
                "JPEG, quality 95, RGB, 4:4:4)",
                f"{DRAWING}/chunk_NNNN-<digest>/": "the generation ledger of the chunk "
                "(job.json, model.json, records/)",
                "manifest.json": "the generator of the appended renders",
                "encoders.json": "the encoder models and revisions of the feature rows",
            },
        )


def append_chunk(
    bank: RenderBank,
    columns: Mapping[str, Sequence],
    files: Mapping[str, Path],
    pictures: Sequence[Path],
) -> None:
    """Add one chunk: row ``i`` of every ``COLUMNS`` entry, of ``files[name]`` (every name of
    ``ARRAYS``) and ``pictures[i]`` are the render of ``columns["caption_row"][i]``.

    The pictures are hard-linked into ``images/`` (copied across file systems) and so are the
    feature files; the chunk exists for readers once ``ids.json`` is written, last.
    """
    count = len(np.asarray(columns["caption_row"]))
    if not count:
        return
    with _writer_lock(bank):
        _append(bank, columns, files, pictures)


@contextmanager
def _writer_lock(bank: RenderBank) -> Iterator[None]:
    """One writer at a time: an exclusive ``flock`` on ``.append.lock`` for the whole append
    (read the chunk list, link the pictures, commit). A second process stops instead of
    racing for the same chunk number; the lock dies with its process."""
    bank.directory.mkdir(parents=True, exist_ok=True)
    with (bank.directory / WRITER_LOCK).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            require(
                False,
                f"Another process is appending to the render bank {bank.directory}",
                repair=f"Wait for it, or remove {WRITER_LOCK} if no render job is running",
            )
        yield


def _append(
    bank: RenderBank,
    columns: Mapping[str, Sequence],
    files: Mapping[str, Path],
    pictures: Sequence[Path],
) -> None:
    rows = np.asarray(columns["caption_row"], dtype=np.int64)
    count = len(rows)
    bank.refresh()  # another instance may have appended since this one read the disk
    if len(np.unique(rows)) != count or (bank.rows_of(rows) >= 0).any():
        raise ValueError("The render bank holds the render of each caption once")
    for name in COLUMNS:
        if name not in columns or len(columns[name]) != count:
            raise ValueError(f"column {name!r} is missing or does not have {count} rows")
    if len(pictures) != count:
        raise ValueError(f"{len(pictures)} pictures for {count} renders")
    for name in ARRAYS:
        array = np.load(files[name], mmap_mode="r", allow_pickle=False)
        if len(array) != count:
            raise ValueError(f"{name} has {len(array)} rows for {count} renders")
        if name in IMAGE_ARRAYS and array.dtype != FEATURE_MAP_DTYPE:
            raise ValueError(
                f"{name} is {array.dtype}; the render bank takes the CLIP feature maps as "
                f"{FEATURE_MAP_DTYPE}"
            )
        if name == "siglip_image" and (array.ndim != 2 or array.dtype != SIGLIP_DTYPE):
            raise ValueError(
                f"{name} is {array.dtype} with shape {list(array.shape)}; the render bank "
                f"takes one {SIGLIP_DTYPE} vector per render ([renders, width])"
            )
        if name in IMAGE_ARRAYS and array.ndim < 2:
            raise ValueError(f"{name} has shape {list(array.shape)}, one feature row per render")
        dtype, tail = bank.array_reference(name)
        if dtype is not None and (array.dtype != dtype or array.shape[1:] != tail):
            raise ValueError(
                f"{name} ({array.dtype}, row shape {list(array.shape[1:])}) does not match "
                f"the dtype/row shape of the bank ({dtype}, {list(tail)})"
            )
    bank.check_identity(write=True)
    for row, source, digest in zip(rows, pictures, columns["sha256"], strict=True):
        _publish_picture(bank, int(row), Path(source), str(digest))
    chunk = bank.directory / CHUNKS / f"chunk_{len(bank.chunks()):04d}"
    if chunk.exists():
        if (chunk / COMMIT).exists():
            raise ValueError(f"{chunk} is committed; the render bank changed while appending")
        shutil.rmtree(chunk)  # the remains of an interrupted append of this bank
    chunk.mkdir(parents=True)
    for name in ARRAYS:
        link_or_copy(Path(files[name]), chunk / f"{name}.npy")
    save_npz(
        chunk / BASE_TABLE,
        compressed=True,
        **{name: np.asarray(columns[name]) for name in COLUMNS},
    )
    write_json(chunk / COMMIT, {"caption_rows": rows.tolist()})
    bank.refresh()


def _publish_picture(bank: RenderBank, caption_row: int, source: Path, digest: str) -> None:
    target = bank.image_path(caption_row)
    if target.exists():  # a picture of an append that died before its commit
        require(
            sha256_file(target) == digest,
            f"{target} holds another picture than the one to append",
            repair="Remove the file if no committed chunk lists this caption row",
        )
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    link_or_copy(source, target)
