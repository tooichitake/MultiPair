"""Where the prepared raw inputs live, and the byte identity of every raw image.

``tools/prepare_resources.py`` downloads or links each source into ``data/raw/<key>`` and writes
``data/raw/prepared-index.json``::

    {"schema": "prepared-index-r18",
     "datasets": {"synthimgcap_coco": {"content_directory": "data/raw/synthimgcap_coco",
                                       "inventory": "data/raw/inventory/synthimgcap_coco.jsonl"}}}

An inventory lists ``{"member", "sha256", "size"}`` per file. Without an index the catalog falls
back to ``data/raw/<key>`` and builds the inventory once by hashing the files (cached).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..utils.env import resolve
from ..utils.integrity import require, sha256_file
from ..utils.io import read_json, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

INDEX = "data/raw/prepared-index.json"
SCHEMA = "prepared-index-r18"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


class MissingInputError(FileNotFoundError):
    """A prepared input is missing; the message says how to prepare it."""


@dataclass(frozen=True)
class ImageFile:
    path: Path
    sha256: str
    size: int


class Catalog:
    """Prepared inputs of one project root; inventories and image maps are read once per key."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._inventories: dict[str, list[dict]] = {}
        self._images: dict[str, dict[str, ImageFile]] = {}
        index_path = root / INDEX
        self.index = (
            read_json(index_path) if index_path.is_file() else {"schema": SCHEMA, "datasets": {}}
        )
        require(
            self.index.get("schema") == SCHEMA,
            f"{index_path} is not a {SCHEMA} index",
            repair="Rebuild it with python tools/prepare_resources.py --only index",
        )

    def content_directory(self, key: str) -> Path:
        entry = self.index["datasets"].get(key, {})
        directory = resolve(self.root, entry.get("content_directory", f"data/raw/{key}"))
        if not directory.is_dir():
            raise MissingInputError(
                f"Prepared input {key!r} is missing at {directory}; run "
                f"python tools/prepare_resources.py --only data --sources {key} "
                "(see sources/DATASET_ACCESS.md)"
            )
        return directory

    def find(self, key: str, name: str, *, scope: tuple[str, ...] = ()) -> Path:
        """The unique file ``name`` below the content directory, preferring ``scope`` folders."""
        base = self.content_directory(key)
        matches = sorted(base.rglob(name))
        if scope:
            scoped = [
                path
                for path in matches
                if any(
                    alias in part.lower()
                    for part in path.relative_to(base).parts[:-1]
                    for alias in scope
                )
            ]
            matches = scoped or matches
        require(
            len(matches) == 1,
            f"Expected one {name} in {base}, found {len(matches)}",
            repair="Prepare the input again with tools/prepare_resources.py",
        )
        return matches[0]

    def inventory(self, key: str) -> list[dict]:
        if key not in self._inventories:
            self._inventories[key] = self._read_inventory(key)
        return self._inventories[key]

    def _read_inventory(self, key: str) -> list[dict]:
        entry = self.index["datasets"].get(key, {})
        path = resolve(self.root, entry.get("inventory", f"data/raw/inventory/{key}.jsonl"))
        if path.is_file():
            return list(read_jsonl(path))
        logger.warning("No inventory for %s; hashing its files once (cached in %s)", key, path)
        base = self.content_directory(key)
        rows = [
            {
                "member": file.relative_to(base).as_posix(),
                "sha256": sha256_file(file),
                "size": file.stat().st_size,
            }
            for file in sorted(base.rglob("*"))
            if file.is_file()
        ]
        write_jsonl(path, rows)
        return rows

    def file_sha256(self, key: str, path: Path) -> str:
        """The SHA-256 the inventory of ``key`` records for a file below its content directory
        (the file itself is not read)."""
        member = path.relative_to(self.content_directory(key)).as_posix()
        for row in self.inventory(key):
            if row["member"] == member:
                return row["sha256"]
        raise MissingInputError(f"{path} is not in the inventory of {key!r}")

    def images(self, key: str) -> dict[str, ImageFile]:
        """Image files of a source keyed by file name (names must be unique)."""
        if key not in self._images:
            self._images[key] = self._read_images(key)
        return self._images[key]

    def _read_images(self, key: str) -> dict[str, ImageFile]:
        base = self.content_directory(key)
        result: dict[str, ImageFile] = {}
        for row in self.inventory(key):
            member = Path(row["member"])
            if member.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            require(
                member.name not in result,
                f"Ambiguous image file name {member.name} in {key}",
                repair="Images of one source need unique file names",
            )
            result[member.name] = ImageFile(base / member, row["sha256"], int(row["size"]))
        require(
            bool(result),
            f"The inventory of {key} lists no images",
            repair="Prepare the input again",
        )
        return result
