"""The render bank of a source: one FLUX.2-klein-4B picture per rendered caption, stored once.

A render is a picture drawn from a caption's own text (no reference image, no check). The bank
keeps the JPEG and the training features of every render of one source (``data/raw/
synthimgcap_<source>_flux4b``): the CLIP B/32 patch tokens and global feature (float16,
``FEATURE_MAP_DTYPE``) and the SigLIP2 image vector. It is *append-only* and every arm of the source
reads it: stage 03 reads the pilot's renders, stage 04 the renders of the selected captions, and an
arm's own ``features/`` store is a *view* (``FeatureStore.set_row_map``) of the bank rows in the
arm's order, so a feature row is stored once whichever arm asks.

Layout::

    manifest.json     the generator (written with the first appended chunk)
    encoders.json     the encoder models and revisions of the feature rows (first appended chunk)
    renders.npz       base part (optional): one row per render, ``COLUMNS`` and more, ascending
                      ``caption_row``; the 542,401 COCO renders are one base part
    features/         base part: a feature store whose row i is row i of ``renders.npz``
    images/<caption_row // 10000:03d>/<caption_row:06d>.jpg    every picture, base and chunks
    chunks/chunk_NNNN/    appended parts: renders.npz, clip_patches.npy, clip_global.npy,
                          siglip_image.npy and ``ids.json``, written LAST
    drawing/          the generation ledgers of the appended chunks (kept as provenance)

Bank row order: the base rows, then chunk 0, chunk 1, ... A chunk without ``ids.json`` (an
interrupted append) does not exist for any reader and is replaced by the next append, so a restart
at any point leaves the bank consistent; the pictures a dead append already linked into ``images/``
are checked against their hash and reused. Nothing is written when the bank is only read, and a
bank with a base part and no chunk is never modified (the COCO dataset).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.feature_store import IMAGE_ARRAYS, FeatureStore
from ..utils.integrity import require, sha256_file, warn_if_differs
from ..utils.io import read_json, write_json

LAYOUT = "render-bank-v1"
ARRAYS = (*IMAGE_ARRAYS, "siglip_image")  # the CLIP maps (float16) and the SigLIP2 vector
# The columns every chunk stores in its ``renders.npz`` (the base part has these and may have more).
COLUMNS = (
    "caption_row",
    "caption_id",
    "image_id",
    "sha256",
    "seed",
    "prompt_tokens",
    "prompt_truncated",
    "width",
    "height",
)
COMMIT = "ids.json"
WRITER_LOCK = ".append.lock"
SIGLIP_DTYPE = np.dtype(np.float32)  # the SigLIP2 image vectors: one row of ``width`` per render
IDENTITY = "encoders.json"
MANIFEST = "manifest.json"
BASE_TABLE = "renders.npz"
BASE_FEATURES = "features"
CHUNKS = "chunks"
IMAGES = "images"
DRAWING = "drawing"
PICTURES_PER_DIRECTORY = 10_000
DICTIONARY = "data_dictionary.json"
# What the files of a bank hold (written next to the manifest with the first appended chunk).
COLUMN_MEANING = {
    "caption_row": "row of the caption in the source's captions table (01_prepare)",
    "caption_id": "caption id (stable across runs)",
    "image_id": "image id of the generation ledger (hash of the settings, request and seed)",
    "sha256": "SHA-256 of the JPEG bytes",
    "seed": "generation seed of the picture (generation.request.attempt_seed)",
    "prompt_tokens": "tokens of the prompt",
    "prompt_truncated": "the prompt was cut at max_sequence_length",
    "width": "picture width in pixels",
    "height": "picture height in pixels",
}


def picture_name(caption_row: int) -> str:
    """The path of a render under the bank directory: ``images/<row // 10000>/<row>.jpg``."""
    return f"{IMAGES}/{caption_row // PICTURES_PER_DIRECTORY:03d}/{caption_row:06d}.jpg"


@dataclass(frozen=True)
class _State:
    """What the disk holds now: committed chunks, the base size and the rows' lookup."""

    chunks: tuple[Path, ...]
    base_rows: int
    caption_rows: np.ndarray  # bank row -> caption row
    order: np.ndarray  # bank rows by ascending caption row
    sorted_rows: np.ndarray  # caption_rows[order]


class RenderBank:
    """Append-only renders and their feature rows, found by caption row."""

    def __init__(self, directory: Path | str, identity: Mapping[str, object] | None = None) -> None:
        """``identity`` names what produced the stored feature rows (encoder models and
        revisions): it is written with the first appended chunk, and a bank opened with another
        one only warns."""
        self.directory = Path(directory)
        self.identity = dict(identity) if identity is not None else None
        self._cache: _State | None = None
        self._identity_checked = False

    # ---- reading ---------------------------------------------------------------------------------

    @property
    def has_base(self) -> bool:
        return (self.directory / BASE_TABLE).is_file()

    def _state(self) -> _State:
        if self._cache is None:
            self._cache = self._load()
        return self._cache

    def _load(self) -> _State:
        parts, base_rows = [], 0
        if self.has_base:
            with np.load(self.directory / BASE_TABLE, allow_pickle=False) as table:
                base = np.asarray(table["caption_row"], dtype=np.int64)
            parts.append(base)
            base_rows = len(base)
        chunks: list[Path] = []
        chunk_root = self.directory / CHUNKS
        if chunk_root.is_dir():
            for path in sorted(chunk_root.glob("chunk_[0-9][0-9][0-9][0-9]")):
                if not (path / COMMIT).is_file():
                    break  # an interrupted append: never read, replaced by the next one
                if path.name != f"chunk_{len(chunks):04d}":
                    raise ValueError(
                        f"The render bank {self.directory} has a gap before {path.name}"
                    )
                parts.append(np.asarray(read_json(path / COMMIT)["caption_rows"], dtype=np.int64))
                chunks.append(path)
        rows = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        if len(sorted_rows) > 1 and (sorted_rows[1:] == sorted_rows[:-1]).any():
            duplicate = int(sorted_rows[1:][sorted_rows[1:] == sorted_rows[:-1]][0])
            raise ValueError(
                f"The render bank {self.directory} holds caption row {duplicate} twice"
            )
        return _State(tuple(chunks), base_rows, rows, order, sorted_rows)

    def refresh(self) -> None:
        """Forget what this object read: the next read sees the chunks another object or process
        committed since (an object holds the state of its first read)."""
        self._cache = None

    def chunks(self) -> list[Path]:
        """The committed chunk directories in order."""
        return list(self._state().chunks)

    def __len__(self) -> int:
        return len(self._state().caption_rows)

    @property
    def caption_rows(self) -> np.ndarray:
        """The caption row of each bank row."""
        return self._state().caption_rows

    def rows_of(self, caption_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """The bank row of each caption row, -1 for a caption without a render."""
        wanted = np.asarray(caption_rows, dtype=np.int64)
        state = self._state()
        if not len(state.sorted_rows):
            return np.full(wanted.shape, -1, dtype=np.int64)
        last = len(state.sorted_rows) - 1
        position = np.minimum(np.searchsorted(state.sorted_rows, wanted), last)
        found = state.sorted_rows[position] == wanted
        return np.where(found, state.order[position], -1).astype(np.int64)

    def covered(self, caption_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """Whether each caption row has a render in the bank."""
        return self.rows_of(caption_rows) >= 0

    def missing(self, caption_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """The distinct caption rows without a render, in order of first appearance."""
        wanted = np.asarray(caption_rows, dtype=np.int64)
        _, first = np.unique(wanted, return_index=True)
        distinct = wanted[np.sort(first)]
        return distinct[~self.covered(distinct)]

    def image_path(self, caption_row: int) -> Path:
        """The render's JPEG (it exists for every covered row)."""
        return self.directory / picture_name(int(caption_row))

    def column(self, name: str) -> np.ndarray:
        """A column of the render table over all bank rows (``COLUMNS`` are in every part)."""
        state = self._state()
        parts = []
        if self.has_base:
            parts.append(self._read_column(self.directory / BASE_TABLE, name))
        for chunk in state.chunks:
            parts.append(self._read_column(chunk / BASE_TABLE, name))
        if not parts:
            raise KeyError(f"The render bank {self.directory} is empty")
        return np.concatenate(parts)

    def caption_ids(self, caption_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """The caption ids the bank stored for covered ``caption_rows`` (the check that the bank
        and the source's captions are the same list)."""
        bank_rows = self.rows_of(caption_rows)
        if (bank_rows < 0).any():
            raise KeyError("caption_ids needs covered caption rows")
        return self.column("caption_id")[bank_rows]

    @staticmethod
    def _read_column(path: Path, name: str) -> np.ndarray:
        with np.load(path, allow_pickle=False) as table:
            if name not in table.files:
                raise KeyError(f"{path} has no column {name!r}; it has {table.files}")
            return table[name]

    # ---- checks ----------------------------------------------------------------------------------

    def _base_entry(self, name: str) -> dict:
        return FeatureStore.open(self.directory / BASE_FEATURES).index["arrays"][name]

    def array_reference(self, name: str) -> tuple[np.dtype | None, tuple[int, ...] | None]:
        """The dtype and row shape every part stores for ``name`` (None before the first part)."""
        chunks = self._state().chunks
        if chunks:
            stored = np.load(chunks[0] / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            return stored.dtype, stored.shape[1:]
        if self.has_base:
            entry = self._base_entry(name)
            return np.dtype(entry["dtype"]), tuple(entry["shape"])
        return None, None

    def check(self) -> None:
        """Every array of every part holds the rows its table lists: a torn or short file would
        shift the rows of every later part without any error at read time."""
        repair = (
            "Restore the file from the arm or the encoder cache that wrote it (hard-linked), or "
            "delete the chunk and its later chunks and ensure the renders again"
        )
        state = self._state()
        if self.has_base:
            store = FeatureStore.open(self.directory / BASE_FEATURES)
            for name in ARRAYS:
                rows = len(store[name])
                require(
                    rows == state.base_rows,
                    f"The base features {name} of {self.directory} hold {rows} rows, "
                    f"renders.npz lists {state.base_rows}",
                    repair=repair,
                )
        for chunk in state.chunks:
            expected = len(read_json(chunk / COMMIT)["caption_rows"])
            for name in ARRAYS:
                path = chunk / f"{name}.npy"
                require(
                    path.is_file(),
                    f"{path} is missing, its ids.json lists {expected}",
                    repair=repair,
                )
                rows = len(np.load(path, mmap_mode="r", allow_pickle=False))
                require(
                    rows == expected,
                    f"{path} has {rows} rows, its ids.json lists {expected}",
                    repair=repair,
                )

    def verify_pictures(
        self,
        sample: int = 100,
        seed: int = 1234,
        caption_rows: Sequence[int] | np.ndarray | None = None,
    ) -> int:
        """Recompute the SHA-256 of ``sample`` seeded random pictures and compare with the table
        (gate R before a stage reads the bank). Returns how many were checked.

        ``caption_rows`` limits the draw to the renders of those captions (an arm's own render
        set, not the whole bank); every one must be in the bank."""
        if caption_rows is None:
            total = len(self)
            candidates = np.arange(total, dtype=np.int64)
        else:
            candidates = self.rows_of(caption_rows)
            if (candidates < 0).any():
                raise KeyError("verify_pictures needs captions that have a render in the bank")
            total = len(candidates)
        if not total:
            return 0
        generator = np.random.default_rng(seed)
        picked = np.sort(candidates[generator.choice(total, min(sample, total), replace=False)])
        hashes = self.column("sha256")
        for row in picked:
            path = self.image_path(int(self.caption_rows[row]))
            require(
                path.is_file(),
                f"The render {path} is missing",
                repair="Restore the picture from the generation ledger under drawing/",
            )
            require(
                sha256_file(path) == str(hashes[row]),
                f"The render {path} differs from the hash in the table",
                repair="Restore the picture from the generation ledger under drawing/",
            )
        return len(picked)

    def check_identity(self, *, write: bool) -> None:
        """Compare the encoders of the stored rows with the identity this bank was opened with (a
        difference only warns); the first appended chunk writes it when ``write``."""
        if self.identity is None or self._identity_checked:
            return
        self._identity_checked = True
        path = self.directory / IDENTITY
        if path.is_file():
            warn_if_differs(
                "render_bank_encoders",
                read_json(path),
                self.identity,
                message=f"The render bank {self.directory} holds rows of other encoders",
            )
        elif write:
            write_json(path, self.identity)

    def record_generator(self, generator: Mapping[str, object]) -> None:
        """The generator of the appended renders (``model_id``, ``revision``, ...), written once; a
        bank drawn by another model or revision only warns. See ``bank_append``."""
        from .bank_append import record_generator

        record_generator(self, generator)

    def append(
        self,
        columns: Mapping[str, Sequence],
        files: Mapping[str, Path],
        pictures: Sequence[Path],
    ) -> None:
        """Add one chunk: row ``i`` of every ``COLUMNS`` entry, of ``files[name]`` (every name of
        ``ARRAYS``) and ``pictures[i]`` are the render of ``columns["caption_row"][i]``. See
        ``bank_append``."""
        from .bank_append import append_chunk

        append_chunk(self, columns, files, pictures)

    # ---- views -----------------------------------------------------------------------------------

    def _stored_rows(self, name: str, bank_rows: np.ndarray) -> tuple[list, np.ndarray]:
        """The segments of array ``name`` (base file ranges, then one file per chunk) and, for each
        bank row, its row in their concatenation."""
        state = self._state()
        segments: list[tuple[Path, int, int | None]] = []
        stored = np.empty(len(bank_rows), dtype=np.int64)
        base_stored = 0
        if self.has_base:
            store = FeatureStore.open(self.directory / BASE_FEATURES)
            entry = store.index["arrays"][name]
            for item in entry["segments"]:
                file = Path(item["file"])
                file = file if file.is_absolute() else store.directory / file
                segments.append((file, int(item["start"]), int(item["stop"])))
                base_stored += int(item["stop"]) - int(item["start"])
            row_map = (
                np.load(store.directory / entry["row_map"], allow_pickle=False)
                if entry.get("row_map")
                else np.arange(base_stored, dtype=np.int64)
            )
            in_base = bank_rows < state.base_rows
            stored[in_base] = row_map[bank_rows[in_base]]
        else:
            in_base = np.zeros(len(bank_rows), dtype=bool)
        stored[~in_base] = base_stored + bank_rows[~in_base] - state.base_rows
        segments.extend((chunk / f"{name}.npy", 0, None) for chunk in state.chunks)
        return segments, stored

    def view(self, caption_rows: Sequence[int] | np.ndarray, out_dir: Path | str) -> None:
        """``out_dir`` as a feature store of the renders of ``caption_rows`` in this order: the
        base ranges and chunk files as segments and the row of each render as the row map (no
        feature row is copied; the bank is not written)."""
        wanted = np.asarray(caption_rows, dtype=np.int64)
        bank_rows = self.rows_of(wanted)
        if (bank_rows < 0).any():
            absent = wanted[bank_rows < 0]
            raise KeyError(
                f"{len(absent)} captions have no render in {self.directory}, e.g. {absent[:5]}"
            )
        self.check_identity(write=False)
        self.check()
        out_dir = Path(out_dir)
        # the view is rebuilt: the files of an earlier call never mix in
        for old in (*out_dir.glob("*.part*.npy"), out_dir / "row_map.npy"):
            old.unlink(missing_ok=True)
        out = FeatureStore(out_dir)
        if len(wanted):
            for name in ARRAYS:
                segments, stored = self._stored_rows(name, bank_rows)
                for file, start, stop in segments:
                    out.add(name, file, start=start, stop=stop)
                out.set_row_map(name, stored)
        out.save()
