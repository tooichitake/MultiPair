"""The training pairs as coordinates over memory-mapped feature banks.

``PairFeatureDataset`` holds only integer (bank, row) coordinates, the loss scores and descriptors
of the read-only banks (never the 41 GB patch bank itself); the banks are mapped on first access.
``direct.DirectLoader`` reads it. Coordinates are built vectorized from row arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..utils.integrity import require
from .feature_store import RowArray

# A pair's coordinate row holds a (bank, row in bank) column pair per field, in this order.
PAIR_FIELDS = ("image_patches", "image_global", "input_ids", "target_ids")
PAIR_COLUMNS = 2 * len(PAIR_FIELDS)
BANK_COLUMNS = tuple(range(0, PAIR_COLUMNS, 2))  # (0, 2, 4, 6): the bank column of every field


def array_descriptor(value: np.ndarray) -> dict:
    """Locate a memmap view in its file (path, dtype, shape, strides, byte offset, size, mtime)."""
    require(
        isinstance(value, np.memmap),
        "Training banks must be read-only memory maps",
        repair="Open feature arrays with np.load(..., mmap_mode='r')",
    )
    root = value
    while isinstance(getattr(root, "base", None), np.memmap):
        root = root.base
    offset = int(root.offset) + int(value.ctypes.data - root.ctypes.data)
    path = Path(value.filename).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "dtype": value.dtype.str,
        "shape": list(value.shape),
        "strides": list(value.strides),
        "offset": offset,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


class _BankRegistry:
    """Assign one bank index per distinct mapped file."""

    def __init__(self) -> None:
        self.descriptors: list[dict] = []
        self._keys: dict[str, int] = {}

    def add(self, array: np.ndarray) -> int:
        descriptor = array_descriptor(array)
        key = f"{descriptor['path']}:{descriptor['offset']}:{descriptor['strides']}"
        if key not in self._keys:
            self._keys[key] = len(self.descriptors)
            self.descriptors.append(descriptor)
        return self._keys[key]

    def coordinates(self, array: RowArray, rows: np.ndarray) -> np.ndarray:
        """(bank, row in bank) for every requested global row."""
        rows = np.asarray(rows, dtype=np.int64)
        result = np.empty((len(rows), 2), dtype=np.int64)
        parts, local = array.locate(rows)
        banks = np.asarray([self.add(segment.array) for segment in array.segments], dtype=np.int64)
        result[:, 0], result[:, 1] = banks[parts], local
        return result


class _MappedBanks:
    """Lazy memmaps of the registered banks."""

    def __init__(self, descriptors: Sequence[dict]) -> None:
        self.descriptors = tuple(descriptors)
        self._arrays: dict[int, np.ndarray] = {}
        self._maps: dict[int, np.memmap] = {}

    def get(self, index: int) -> np.ndarray:
        index = int(index)
        if index not in self._arrays:
            descriptor = self.descriptors[index]
            path = Path(descriptor["path"])
            stat = path.stat()
            require(
                (stat.st_size, stat.st_mtime_ns) == (descriptor["size"], descriptor["mtime_ns"]),
                f"Feature bank {path} changed while it was in use",
                repair="Restart the stage; never rewrite a bank a running fit reads",
            )
            mapping = np.memmap(path, mode="r", dtype=np.uint8)
            self._maps[index] = mapping
            self._arrays[index] = np.ndarray(
                tuple(descriptor["shape"]),
                dtype=np.dtype(descriptor["dtype"]),
                buffer=mapping,
                offset=descriptor["offset"],
                strides=tuple(descriptor["strides"]),
            )
        return self._arrays[index]


class PairFeatureDataset(Dataset):
    """Training pairs: CLIP patch/global rows of the image, token rows of the caption, a loss score.

    An item holds the ``PAIR_FIELDS`` arrays and ``loss_weights``. ``coordinates`` has
    ``PAIR_COLUMNS`` columns: (bank, row) of every ``PAIR_FIELDS`` entry.
    """

    def __init__(
        self, coordinates: np.ndarray, descriptors: Sequence[dict], scores: np.ndarray
    ) -> None:
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.scores = np.asarray(scores, dtype=np.float64)
        require(
            self.coordinates.shape == (len(self.scores), PAIR_COLUMNS),
            f"Pair coordinates need {PAIR_COLUMNS} columns",
            repair="Build the dataset with PairFeatureDataset.build",
        )
        self.banks = _MappedBanks(descriptors)

    @property
    def descriptors(self) -> tuple[dict, ...]:
        return self.banks.descriptors

    @classmethod
    def build(
        cls,
        *,
        image_patches: RowArray,
        image_global: RowArray,
        input_ids: RowArray,
        target_ids: RowArray,
        image_rows: np.ndarray,
        caption_rows: np.ndarray,
        scores: np.ndarray,
    ) -> PairFeatureDataset:
        registry = _BankRegistry()
        coordinates = np.concatenate(
            (
                registry.coordinates(image_patches, image_rows),
                registry.coordinates(image_global, image_rows),
                registry.coordinates(input_ids, caption_rows),
                registry.coordinates(target_ids, caption_rows),
            ),
            axis=1,
        )
        require(
            np.isfinite(scores).all(),
            "Training loss scores must be finite",
            repair="Check the scoring features of the pairs",
        )
        return cls(coordinates, registry.descriptors, scores)

    def __len__(self) -> int:
        return len(self.coordinates)

    def __getitem__(self, index: int) -> dict:
        row = self.coordinates[index]
        item = {
            name: self.banks.get(row[column])[row[column + 1]]
            for name, column in zip(PAIR_FIELDS, BANK_COLUMNS, strict=True)
        }
        item["loss_weights"] = self.scores[index]
        return item
