"""Caption and image tables: one JSONL row per record plus a metadata file.

Rows are addressed by their position (``row``); stable IDs identify the source record. Tables are
written once by the prepare stage with every column below; ``CaptionTable`` / ``ImageTable`` load
only the columns the stages read.

Layout of a table directory::

    captions.jsonl   caption_id, text, split, source_namespace, source_key, source_version,
                     source_image_key
    images.jsonl     image_id, path, sha256, split, source_namespace, source_key, source_version,
                     caption_row (conditioning caption, -1 if none), origin; a benchmark's rows
                     add reference_mean_words (words per reference, averaged over the image's
                     references)
    metadata.json    counts and source description
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..utils.integrity import ordered_strings_sha256, require
from ..utils.io import read_json, read_jsonl, write_json, write_jsonl

CAPTION_FIELDS = (
    "caption_id",
    "text",
    "split",
    "source_namespace",
    "source_key",
    "source_version",
    "source_image_key",
)
IMAGE_FIELDS = (
    "image_id",
    "path",
    "sha256",
    "split",
    "source_namespace",
    "source_key",
    "source_version",
    "caption_row",
    "origin",
)
BENCHMARK_IMAGE_FIELDS = (*IMAGE_FIELDS, "reference_mean_words")


def caption_record(
    caption_id: str, text: str, namespace: str, key: str, version: str, image_key: str | None
) -> dict:
    """One ``captions.jsonl`` row of a training caption."""
    return {
        "caption_id": caption_id,
        "text": text,
        "split": "train",
        "source_namespace": namespace,
        "source_key": key,
        "source_version": version,
        "source_image_key": image_key,
    }


def image_record(
    image_id: str,
    path: str,
    sha256: str,
    *,
    split: str,
    namespace: str,
    key: str,
    version: str,
    caption_row: int,
    origin: str,
) -> dict:
    """One ``images.jsonl`` row (``caption_row`` -1 when no caption conditioned the image)."""
    return {
        "image_id": image_id,
        "path": path,
        "sha256": sha256,
        "split": split,
        "source_namespace": namespace,
        "source_key": key,
        "source_version": version,
        "caption_row": caption_row,
        "origin": origin,
    }


def _read_columns(path: Path, fields: Sequence[str]) -> dict[str, list]:
    columns: dict[str, list] = {name: [] for name in fields}
    for row in read_jsonl(path):
        for name in fields:
            columns[name].append(row.get(name))
    return columns


@dataclass
class CaptionTable:
    """The ``caption_id`` and ``text`` columns of ``captions.jsonl`` (the columns stages read)."""

    ids: list[str]
    texts: list[str]

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def load(cls, directory: Path | str) -> CaptionTable:
        directory = Path(directory)
        columns = _read_columns(directory / "captions.jsonl", ("caption_id", "text"))
        table = cls(columns["caption_id"], columns["text"])
        require(
            len(set(table.ids)) == len(table.ids),
            f"{directory}/captions.jsonl has duplicate caption IDs",
            repair="Rerun the prepare stage",
        )
        return table


@dataclass
class ImageTable:
    """The ``image_id``, ``path``, ``sha256`` and ``caption_row`` columns of ``images.jsonl``."""

    ids: list[str]
    paths: list[str]
    sha256: list[str]
    caption_rows: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def load(cls, directory: Path | str) -> ImageTable:
        columns = _read_columns(
            Path(directory) / "images.jsonl", ("image_id", "path", "sha256", "caption_row")
        )
        rows = np.asarray(
            [-1 if value is None else value for value in columns["caption_row"]], dtype=np.int64
        )
        return cls(columns["image_id"], columns["path"], columns["sha256"], rows)

    def pixels_order_sha256(self) -> str:
        """Ordered identity of the image bytes (the encoder cache key of an image job)."""
        return ordered_strings_sha256(self.sha256)


def write_caption_rows(
    directory: Path | str, rows: Iterable[dict], *, metadata: dict | None = None
) -> int:
    directory = Path(directory)
    count = write_jsonl(
        directory / "captions.jsonl",
        ({name: row.get(name) for name in CAPTION_FIELDS} for row in rows),
    )
    _update_metadata(directory, "captions", {"count": count, **(metadata or {})})
    return count


def write_image_rows(
    directory: Path | str,
    rows: Iterable[dict],
    *,
    fields: Sequence[str] = IMAGE_FIELDS,
    metadata: dict | None = None,
) -> int:
    """Write ``images.jsonl`` with the columns ``fields`` (the pool's, or a benchmark's)."""
    directory = Path(directory)
    count = write_jsonl(
        directory / "images.jsonl", ({key: row.get(key) for key in fields} for row in rows)
    )
    _update_metadata(directory, "images", {"count": count, **(metadata or {})})
    return count


def _update_metadata(directory: Path, section: str, values: dict) -> None:
    path = directory / "metadata.json"
    current = read_json(path) if path.is_file() else {}
    current[section] = values
    write_json(path, current)


# --------------------------------------------------------------------------------------------------
# Record ids
# --------------------------------------------------------------------------------------------------


def stable_source_id(
    kind: str, source_namespace: str, source_record_key: str, source_version: str = ""
) -> str:
    for label, value in (
        ("kind", kind),
        ("source_namespace", source_namespace),
        ("source_record_key", source_record_key),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string")
    if not isinstance(source_version, str):
        raise TypeError("source_version must be a string")
    payload = json.dumps(
        [kind, source_namespace, source_record_key, source_version],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{kind}:{sha256(payload).hexdigest()}"
