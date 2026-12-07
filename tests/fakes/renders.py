"""Fakes for the render bank: a fake generator, a fake encoder and a synthetic base part."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from caption_curation.data.feature_store import FEATURE_MAP_DTYPE, FeatureStore
from caption_curation.generation.recipes import GenerationSettings
from caption_curation.generation.request import GenerationRequest
from caption_curation.render.bank import ARRAYS, picture_name
from caption_curation.render.draw import render_seed
from caption_curation.utils.io import save_npz

# ---------------------------------------------------------------------------------------------
# CPU stand-ins for the generator and the encoders
# ---------------------------------------------------------------------------------------------

FEATURE_SHAPES = {"clip_patches": (3, 2), "clip_global": (2,), "siglip_image": (4,)}


def caption_lists(count: int) -> tuple[list[str], list[str]]:
    """Caption ids and texts of a source of ``count`` captions (all distinct)."""
    return [f"caption:{i:04d}" for i in range(count)], [
        f"a picture number {i}" for i in range(count)
    ]


def picture_bytes(text: str, size: int = 16) -> bytes:
    """A JPEG that depends on the caption text alone (a repeated draw is byte-identical)."""
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    pixels = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=95, subsampling=0)
    return buffer.getvalue()


def sha_of(row: int) -> str:
    """The SHA-256 of the picture drawn for caption ``row`` of ``caption_lists``."""
    return hashlib.sha256(picture_bytes(f"a picture number {row}")).hexdigest()


def snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    """(size, mtime) of every file under ``directory``: unchanged means not written."""
    return {
        str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def feature_rows(name: str, sha256: Sequence[str]) -> np.ndarray:
    """The fake feature rows of pictures: row i is a function of the picture hash and the array."""
    dtype = FEATURE_MAP_DTYPE if name != "siglip_image" else np.dtype(np.float32)
    values = [int(digest[:6], 16) % 1000 + len(name) for digest in sha256]
    return np.stack([np.full(FEATURE_SHAPES[name], float(v), dtype) for v in values])


class FakeEncode:
    """Stands in for ``encode.picture_encoder``: writes the arrays of ``ARRAYS`` under
    ``directory`` (one folder per call) and records what each call was asked."""

    def __init__(self, directory: Path) -> None:
        self.directory, self.calls = Path(directory), []

    def __call__(self, pictures: Sequence[Path], sha256: Sequence[str]) -> dict[str, Path]:
        self.calls.append((list(pictures), list(sha256)))
        folder = self.directory / f"encode{len(self.calls)}"
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for name in ARRAYS:
            files[name] = folder / f"{name}.npy"
            np.save(files[name], feature_rows(name, sha256))
        return files


class FakeGenerate:
    """Stands in for ``draw.runner_generate``: a real tiny JPEG per request under
    ``directory/images`` and the ledger row the runner would return. ``failing`` keys fail their
    slot; ``interrupt_on_call`` raises after that many calls (a killed run); ``wrong_seed`` gives
    every slot a seed the request does not have; ``name(request, slot)`` names the picture file
    (default: the slot number), so that a fake encoder can tell which caption a picture shows;
    ``salt`` is added to the caption before the picture is made (another renderer draws other
    pixels of the same caption)."""

    def __init__(
        self,
        settings: GenerationSettings,
        root: Path,
        *,
        failing: Sequence[str] = (),
        interrupt_on_call: int | None = None,
        wrong_seed: bool = False,
        name: Callable[[GenerationRequest, int], str] | None = None,
        salt: str = "",
    ) -> None:
        self.name, self.salt = name or (lambda request, slot: f"{slot:08d}.jpg"), salt
        self.settings, self.root = settings, Path(root)
        self.failing, self.interrupt_on_call, self.wrong_seed = (
            set(failing),
            interrupt_on_call,
            wrong_seed,
        )
        self.calls: list[tuple[list[GenerationRequest], Path]] = []

    def __call__(self, requests: list[GenerationRequest], directory: Path) -> list[dict]:
        if self.interrupt_on_call is not None and len(self.calls) == self.interrupt_on_call:
            raise KeyboardInterrupt
        self.calls.append((list(requests), Path(directory)))
        (Path(directory) / "images").mkdir(parents=True, exist_ok=True)
        rows = []
        for slot, request in enumerate(requests):
            row = {"key": request.key, "caption_id": request.caption_id, "slot": slot}
            if request.key in self.failing:
                rows.append({**row, "status": "failed", "error": "fake failure"})
                continue
            data = picture_bytes(request.caption + self.salt)
            path = Path(directory) / "images" / self.name(request, slot)
            path.write_bytes(data)
            seed = render_seed(self.settings, request.caption_id, request.caption)
            rows.append(
                {
                    **row,
                    "status": "complete",
                    "path": str(path.relative_to(self.root)),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "seed": seed + 1 if self.wrong_seed else seed,
                    "image_id": "image:" + hashlib.sha256(request.key.encode()).hexdigest(),
                    "prompt_tokens": 7,
                    "prompt_truncated": False,
                    "width": 16,
                    "height": 16,
                }
            )
        return rows

    @property
    def requested_keys(self) -> list[str]:
        return [request.key for requests, _ in self.calls for request in requests]


def make_base_part(
    directory: Path, caption_rows: Sequence[int], ids: Sequence[str], texts: Sequence[str]
) -> list[str]:
    """A base part in the layout of the COCO dataset: ``renders.npz``, a feature store of two
    part files plus a ``row_map`` that skips one duplicate stored row, and the pictures in
    ``images/``. Returns the picture hashes in bank order."""
    directory = Path(directory)
    rows = np.asarray(sorted(caption_rows), dtype=np.int64)
    pictures = [picture_bytes(texts[r]) for r in rows]
    sha256 = [hashlib.sha256(data).hexdigest() for data in pictures]
    for row, data in zip(rows, pictures, strict=True):
        target = directory / picture_name(int(row))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    save_npz(
        directory / "renders.npz",
        caption_row=rows,
        caption_id=np.asarray([ids[r] for r in rows]),
        image_id=np.asarray([f"image:{r}" for r in rows]),
        sha256=np.asarray(sha256),
        seed=np.arange(len(rows), dtype=np.int64),
        prompt_tokens=np.full(len(rows), 7, np.int16),
        prompt_truncated=np.zeros(len(rows), bool),
        width=np.full(len(rows), 16, np.int16),
        height=np.full(len(rows), 16, np.int16),
        source=np.zeros(len(rows), np.int8),  # a column only the base part has
    )
    stored_hashes = ["dd" * 32, *sha256]  # the first stored row is a duplicate the row map skips
    store, scratch = FeatureStore(directory / "features"), directory / "scratch"
    scratch.mkdir()
    cut = max(1, len(rows) // 2)
    for name in ARRAYS:
        full = feature_rows(name, stored_hashes)
        for index, (start, stop) in enumerate(((0, cut), (cut, len(full)))):
            np.save(scratch / f"{name}-{index}.npy", full[start:stop])
            store.add(name, scratch / f"{name}-{index}.npy")
        store.set_row_map(name, np.arange(1, len(rows) + 1, dtype=np.int64))
    store.save()
    np.save(directory / "row_of_caption.npy", np.arange(len(rows)))  # not read: derived
    return sha256


def fake_chunk(
    directory: Path, rows: Sequence[int], ids: Sequence[str], texts: Sequence[str], tag: str
) -> tuple[dict, dict[str, Path], list[Path]]:
    """The arguments of ``RenderBank.append`` for the renders of ``rows``: the table columns, the
    feature files and the picture files (all under ``directory``, named by ``tag``)."""
    folder = Path(directory) / f"pictures-{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    pictures, sha256 = [], []
    for row in rows:
        data = picture_bytes(texts[row])
        pictures.append(folder / f"{row}.jpg")
        pictures[-1].write_bytes(data)
        sha256.append(hashlib.sha256(data).hexdigest())
    columns = {
        "caption_row": np.asarray(rows, dtype=np.int64),
        "caption_id": np.asarray([ids[r] for r in rows]),
        "image_id": np.asarray([f"image:{r}" for r in rows]),
        "sha256": np.asarray(sha256),
        "seed": np.asarray(rows, dtype=np.int64) + 1000,
        "prompt_tokens": np.full(len(rows), 7, np.int16),
        "prompt_truncated": np.zeros(len(rows), bool),
        "width": np.full(len(rows), 16, np.int16),
        "height": np.full(len(rows), 16, np.int16),
    }
    files = FakeEncode(Path(directory) / f"encoded-{tag}")(pictures, sha256)
    return columns, files, pictures


def assert_features(directory: Path, rows: list[int]) -> None:
    """The view at ``directory`` holds the fake features of the pictures of ``rows``, in order."""
    store = FeatureStore.open(directory)
    for name in ARRAYS:
        np.testing.assert_array_equal(store[name][:], feature_rows(name, [sha_of(r) for r in rows]))
