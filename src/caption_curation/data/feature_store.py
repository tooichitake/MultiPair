"""Feature store: named arrays made of row ranges of read-only ``.npy`` memory maps.

A store never copies a bank. Adding a file hard-links it into the store directory (the inode is
shared, so the reused 41 GB CLIP patch bank is never copied) and records a fingerprint; opening
compares the fingerprint and only warns when it differs. New rows (generated images) are appended as
further segments. Reads gather rows in ascending file order and refuse gathers above 256 MB.

One array has one dtype (from the ``.npy`` header). The CLIP feature maps (``IMAGE_ARRAYS``) are
float16 (``FEATURE_MAP_DTYPE``); ``FeatureStore.add``, ``RowArray`` and ``ImageBank.append`` refuse
rows of another dtype.

``index.json``::

    {"schema": "feature-store-v1",
     "arrays": {"clip_patches": {
         "dtype": "float16", "shape": [49, 768],
         "segments": [{"file": "clip_patches.part000.npy", "start": 0, "stop": 542401,
                       "fingerprint": {...}}],
         "row_map": "row_map.npy"}}}      # optional: a view, row i reads bank row row_map[i]

A view shares the stored rows of other arms (the image bank of stage 04): ``row_map`` lists, for
each row of the array, the row of the concatenated segments it reads. ``RowArray.concat`` joins
arrays and views, so the training and metric code reads views like any array.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.env import relative_to_root
from ..utils.integrity import fingerprint, require, warn_if_differs
from ..utils.io import read_json, write_json
from ..utils.memory import release_input, release_mapping

SCHEMA = "feature-store-v1"
MAX_GATHER_BYTES = 256 * 1024**2
# The frozen CLIP head of the pool store: ln_post weight and bias, visual projection [768, 512].
CLIP_HEADS = ("clip_ln_weight", "clip_ln_bias", "clip_projection")
# Pool-store arrays that take a whole file: caption embeddings, pool image SigLIP rows, CLIP head.
POOL_ARRAYS = ("siglip_text", "siglip_image", "sbert_text", "clip_text", *CLIP_HEADS)
# The CLIP image bank holds the pool rows followed by the primary validation split's rows; the pool
# store and the validation store each take their row range of the same file.
IMAGE_ARRAYS = ("clip_patches", "clip_global")
# Storage dtype of those feature maps (the 49 x 768 patch tokens and the 512-wide global feature
# of a picture, ``clip_tokens`` / ``clip_global`` in the encoder caches): float16 on disk, user
# decision of 2026-11-04 ("from now on we use fp16 feature maps only"). The encoder computes in
# float32 and casts once, when it writes the rows; readers cast to float32 on the device
# (``to_device``) or to float64 in the metrics. SigLIP2, CLIP-text and MiniLM vectors and the CLIP
# head stay float32.
FEATURE_MAP_DTYPE = np.dtype(np.float16)

_DTYPE_REPAIR = "Encode the new rows with the same encoder settings"


@dataclass(frozen=True)
class Segment:
    array: np.ndarray  # memmap of the whole file
    start: int
    stop: int

    def __len__(self) -> int:
        return self.stop - self.start


class RowArray:
    """Read-only concatenation of memmap row ranges with sorted, bounded gathers."""

    def __init__(self, segments: Sequence[Segment], row_map: np.ndarray | None = None) -> None:
        if not segments:
            raise ValueError("A feature array needs at least one segment")
        tail, dtype = segments[0].array.shape[1:], segments[0].array.dtype
        for segment in segments:
            require(
                segment.array.dtype == dtype,
                f"Feature segments disagree on dtype: {dtype} and {segment.array.dtype}",
                repair=_DTYPE_REPAIR,
            )
            require(
                segment.array.shape[1:] == tail
                and 0 <= segment.start <= segment.stop <= len(segment.array),
                "Feature segments disagree on row shape or bounds",
                repair="Rebuild the feature store index of this stage",
            )
        self.segments = tuple(segments)
        self.ends = np.cumsum([len(segment) for segment in self.segments])
        stored = int(self.ends[-1])
        self.row_map = None if row_map is None else np.asarray(row_map, dtype=np.int64)
        if self.row_map is not None:
            require(
                self.row_map.ndim == 1
                and (self.row_map.size == 0 or self.row_map.min() >= 0)
                and (self.row_map.size == 0 or self.row_map.max() < stored),
                "A feature view points outside its stored rows",
                repair="Rebuild the feature store index of this stage",
            )
        self.shape = (stored if self.row_map is None else len(self.row_map), *tail)
        self.dtype = dtype
        self.ndim = len(self.shape)

    @classmethod
    def of(cls, array: np.ndarray) -> RowArray:
        """All rows of one memory-mapped array (e.g. the token arrays) as a single segment."""
        return cls([Segment(array, 0, len(array))])

    @classmethod
    def concat(cls, arrays: Sequence[RowArray]) -> RowArray:
        """The rows of ``arrays`` one after the other, as one array over all their segments (a view
        when any of them is a view); no row is copied."""
        segments = [segment for array in arrays for segment in array.segments]
        if all(array.row_map is None for array in arrays):
            return cls(segments)
        maps, offset = [], 0
        for array in arrays:
            stored = int(array.ends[-1])
            local = array.row_map if array.row_map is not None else np.arange(stored)
            maps.append(local + offset)
            offset += stored
        return cls(segments, np.concatenate(maps))

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def row_bytes(self) -> int:
        return int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize

    def locate(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(segment index, row inside the segment's file) of each global row."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= len(self)):
            raise IndexError("Feature row outside the store")
        if self.row_map is not None:
            rows = self.row_map[rows]
        parts = np.searchsorted(self.ends, rows, side="right")
        begins = np.concatenate(([0], self.ends[:-1]))[parts]
        starts = np.asarray([segment.start for segment in self.segments], dtype=np.int64)[parts]
        return parts, rows - begins + starts

    def take(self, rows: Sequence[int] | np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size * self.row_bytes > MAX_GATHER_BYTES:
            raise MemoryError(
                f"Gathering {rows.size} feature rows exceeds {MAX_GATHER_BYTES} bytes"
            )
        parts, local = self.locate(rows)
        result = np.empty((rows.size, *self.shape[1:]), dtype=self.dtype)
        for part in np.unique(parts):
            selected = np.flatnonzero(parts == part)
            order = selected[np.argsort(local[selected], kind="stable")]
            result[order] = self.segments[part].array[local[order]]
        return result

    def __getitem__(self, index: int | slice | np.ndarray) -> np.ndarray:
        if isinstance(index, (int, np.integer)):
            row = int(index) + (len(self) if index < 0 else 0)
            return self.take(np.asarray([row]))[0]
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return self._slice(start, stop)
            return self.take(np.arange(start, stop, step))
        return self.take(np.asarray(index))

    def _slice(self, start: int, stop: int) -> np.ndarray:
        if (stop - start) * self.row_bytes > MAX_GATHER_BYTES:
            raise MemoryError("Feature slice exceeds 256 MB; read bounded row blocks")
        if self.row_map is not None:
            return self.take(np.arange(start, stop))
        pieces, position = [], 0
        for segment in self.segments:
            begin, end = max(start, position), min(stop, position + len(segment))
            if begin < end:
                offset = segment.start - position
                pieces.append(segment.array[begin + offset : end + offset])
            position += len(segment)
        if not pieces:
            return np.empty((0, *self.shape[1:]), dtype=self.dtype)
        return np.concatenate(pieces) if len(pieces) > 1 else np.array(pieces[0])

    def release(self, *, drop_cache: bool = False) -> None:
        """Drop the process's page-table residency of every segment's map (the rows stay valid).
        ``drop_cache`` also asks the kernel to forget the segments' files in the page cache: use
        it after a read that will not be repeated soon (a bank uploaded to the GPU, a gather of
        loss weights), not between two passes over the same rows."""
        for segment in self.segments:
            if drop_cache:
                release_input(segment.array)
            else:
                release_mapping(segment.array)


class FeatureStore:
    """A directory of named ``RowArray`` features with a JSON index."""

    def __init__(self, directory: Path | str, index: dict | None = None) -> None:
        self.directory = Path(directory)
        self.index = index or {"schema": SCHEMA, "arrays": {}}

    # ---- reading ---------------------------------------------------------------------------------

    @classmethod
    def open(cls, directory: Path | str) -> FeatureStore:
        directory = Path(directory)
        path = directory / "index.json"
        if path.is_file():
            return cls(directory, read_json(path))
        raise FileNotFoundError(f"No feature store index in {directory}")

    def __getitem__(self, name: str) -> RowArray:
        entry = self.index["arrays"].get(name)
        if entry is None:
            raise KeyError(f"Feature array {name!r} is not in {self.directory}")
        segments = []
        for item in entry["segments"]:
            file = self._file(item["file"])
            warn_if_differs(
                "feature_file",
                item["fingerprint"],
                fingerprint(file),
                message=f"{file} changed since it was added to the store",
                file=str(file),
            )
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            segments.append(Segment(array, int(item["start"]), int(item["stop"])))
        row_map = entry.get("row_map")
        return RowArray(
            segments, None if not row_map else np.load(self._file(row_map), allow_pickle=False)
        )

    def load_small(self, name: str) -> np.ndarray:
        """A whole small array (heads, IDs) in memory."""
        array = self[name]
        require(
            len(array) * array.row_bytes <= MAX_GATHER_BYTES,
            f"{name} is not a small array",
            repair="Read it with take in bounded row blocks",
        )
        return array[:]

    def _file(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else self.directory / path

    # ---- writing ---------------------------------------------------------------------------------

    def add(
        self,
        name: str,
        file: Path | str,
        *,
        start: int = 0,
        stop: int | None = None,
    ) -> None:
        """Append rows ``[start, stop)`` of a ``.npy`` file to array ``name``.

        The file is hard-linked into the store directory when possible (else referenced in place).
        """
        file = Path(file).resolve()
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        entry = self.index["arrays"].setdefault(
            name, {"dtype": str(array.dtype), "shape": list(array.shape[1:]), "segments": []}
        )
        require(
            entry["dtype"] == str(array.dtype) and entry["shape"] == list(array.shape[1:]),
            f"{file} ({array.dtype}, row shape {list(array.shape[1:])}) does not match the "
            f"dtype/row shape of feature {name} ({entry['dtype']}, {entry['shape']})",
            repair=_DTYPE_REPAIR,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        stored = self.directory / f"{name}.part{len(entry['segments']):03d}.npy"
        if stored.exists() and not stored.samefile(file):
            # The link of an earlier attempt over another file would be read instead of the new one.
            stored.unlink()
        if not stored.exists():
            try:
                os.link(file, stored)
            except OSError:
                stored = file
        entry["segments"].append(
            {
                "file": relative_to_root(self.directory, stored),
                "start": int(start),
                "stop": int(len(array) if stop is None else stop),
                "fingerprint": fingerprint(stored),
            }
        )

    def set_row_map(self, name: str, rows: np.ndarray, file: str = "row_map.npy") -> None:
        """Make array ``name`` a view: row ``i`` reads row ``rows[i]`` of its segments."""
        require(name in self.index["arrays"], f"No feature array {name!r} to map", repair="add it")
        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(self.directory / file, np.asarray(rows, dtype=np.int64), allow_pickle=False)
        self.index["arrays"][name]["row_map"] = file

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(self.directory / "index.json", self.index)


def write_pool_stores(
    files: Mapping[str, Path],
    *,
    pool_rows: int,
    validation_rows: int,
    pool_directory: Path,
    validation_directory: Path,
) -> FeatureStore:
    """The pool store and the primary validation store over the shared stage-02 files.

    ``files`` maps every ``POOL_ARRAYS`` and ``IMAGE_ARRAYS`` name to its ``.npy`` file; the CLIP
    image files hold ``pool_rows`` pool rows followed by ``validation_rows`` validation rows.
    """
    store = FeatureStore(pool_directory)
    for name in POOL_ARRAYS:
        store.add(name, files[name])
    for name in IMAGE_ARRAYS:
        store.add(name, files[name], start=0, stop=pool_rows)
    store.save()
    validation = FeatureStore(validation_directory)
    for name in IMAGE_ARRAYS:
        validation.add(name, files[name], start=pool_rows, stop=pool_rows + validation_rows)
    validation.save()
    return store


def method_image_arrays(
    pool: FeatureStore, generated: FeatureStore | None, names: tuple[str, ...]
) -> dict[str, RowArray]:
    """Feature arrays over a method's image index: the pool rows, then its generated images (an
    arm that kept no generated image has an empty view, which adds nothing). A method's
    ``pairs.npz`` image rows address this concatenation without copying either part."""
    arrays = {name: pool[name] for name in names}
    if generated is not None and generated.index["arrays"]:
        arrays = {name: RowArray.concat([arrays[name], generated[name]]) for name in names}
    return arrays


def load_clip_heads(pool: FeatureStore) -> dict[str, np.ndarray]:
    """The frozen CLIP ``ln_post`` / projection head PCM-Net is built with (pool store arrays)."""
    return {name: pool.load_small(name) for name in CLIP_HEADS}
