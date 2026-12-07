"""The one module that opens picture files: the pictures the example figures show.

A picture is found through a stage record and checked against it. A pool picture is a row of the
stage-01 image table (``01_prepare/tables/images.jsonl``: the path and the SHA-256 of the file), a
test picture a row of the benchmark's image table, a render a row of the arm's ``renders.npz``
(the caption row and the SHA-256 of the render) in the render bank the arm's ``summary.json``
names (``recipe.bank_directory``; the report never guesses a path). The file is hashed through
``Records.register`` (so the manifest names its SHA-256) and a hash that is not the record's is a
``ChangedFileError``; a missing file is a ``MissingPictureError``. ``crop`` and ``jpeg`` make the
crops the figures print; ``crop`` resizes with the Lanczos filter, so a crop with fewer source
pixels than the figure needs is resampled up (``source_width`` tells which).
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..render.bank import picture_name
from .errors import BadInputError, ChangedFileError, MissingPictureError
from .read import Records
from .study import Profile

POOL, TEST = "SD", "test"
RENDERER_LABEL = {"flux4b": "FLUX", "sd14": "SD1.4"}  # what a render is called in a figure
JPEG_QUALITY = 92


def file_suffix(kind: str) -> str:
    """The part of a picture file's name that tells its kind (``SD`` -> ``sd``, ``SD1.4`` ->
    ``sd14``)."""
    return re.sub(r"[^a-z0-9]", "", kind.lower())


@dataclass(frozen=True)
class Picture:
    """A picture file of the study: what it is (``SD`` pool picture, ``FLUX`` render, ``test``
    image), its path from the project root and its SHA-256, checked against the stage record."""

    kind: str
    file: str
    sha256: str


def read_image(records: Records, file: str, sha256: str, *, record: str) -> Image.Image:
    """The picture ``file`` (a path from the project root) as RGB, after its SHA-256 has been
    checked against ``sha256``, which the stage record ``record`` names."""
    path = records.study.root / file
    if not path.is_file():
        raise MissingPictureError(path, what=record)
    found = records.register(path)
    if found != sha256:
        raise ChangedFileError(path, found, sha256, record=record)
    with Image.open(path) as image:
        return image.convert("RGB")


def source_width(image: Image.Image, aspect: float) -> int:
    """The width in pixels of the centre crop of ``image`` to ``width / height = aspect`` (the
    pixels the figure's picture has before it is resized)."""
    w, h = image.size
    return round(h * aspect) if w / h > aspect else w


def crop(image: Image.Image, aspect: float, width: int) -> Image.Image:
    """The centre crop of ``image`` to ``width / height = aspect``, resized to ``width`` pixels
    wide (the picture of a figure is cropped, never stretched)."""
    w, h = image.size
    if w / h > aspect:
        cut = round(h * aspect)
        left = (w - cut) // 2
        image = image.crop((left, 0, left + cut, h))
    else:
        cut = round(w / aspect)
        top = (h - cut) // 2
        image = image.crop((0, top, w, top + cut))
    return image.resize((width, round(width / aspect)), Image.LANCZOS)


def jpeg(image: Image.Image) -> bytes:
    """The picture as JPEG bytes (the quality of the figures of the paper)."""
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=JPEG_QUALITY)
    return stream.getvalue()


class Pictures:
    """The pictures of one profile: its pool, its benchmark images and the renders of its arms."""

    def __init__(self, records: Records, profile: Profile) -> None:
        self.records, self.profile = records, profile

    def picture(self, kind: str, file: str, recorded: str, record: str) -> Picture:
        """The picture ``file`` of a record that names its SHA-256 (checked here)."""
        read_image(self.records, file, recorded, record=record).close()
        return Picture(kind, file, recorded)

    def pool(self, caption_rows: Iterable[int]) -> dict[int, Picture]:
        """The SD picture of each caption row (pool picture ``r`` belongs to caption ``r``)."""
        table = self.records.rows(self.profile, "images", caption_rows)
        return {
            row: self.picture(POOL, record["path"], record["sha256"], "01_prepare/tables/images")
            for row, record in table.items()
        }

    def test(self, benchmark: str, split: str, image_ids: Sequence[str]) -> dict[str, Picture]:
        """The picture of each image id of a benchmark split."""
        table = {
            record["image_id"]: record
            for record in self.records.get(
                self.profile, "benchmark_images", dataset=benchmark, split=split
            )
        }
        absent = [name for name in image_ids if name not in table]
        if absent:
            raise BadInputError(
                f"{benchmark}/{split}/images.jsonl",
                f"has no image {absent[:3]}",
                repair="Use image ids of the benchmark split's table",
            )
        record = f"01_prepare/benchmarks/{benchmark}/{split}/images"
        return {
            name: self.picture(TEST, table[name]["path"], table[name]["sha256"], record)
            for name in image_ids
        }

    def arm(self, arm: str) -> ArmPictures:
        return ArmPictures(self, arm)


class ArmPictures:
    """The union pool of one arm: the SD pictures of the source and the arm's renders. A pair's
    image row ``r`` below the pool size is the SD picture of caption ``r``; above it, position
    ``r - pool size`` of the arm's render set."""

    def __init__(self, pictures: Pictures, arm: str) -> None:
        records, profile = pictures.records, pictures.profile
        summary = records.get(profile, "pairing_summary", arm=arm)
        self.pictures, self.arm = pictures, arm
        self.pool_size: int = summary["pool"]["sd_pictures"]
        self.bank: str | None = summary["recipe"]["bank_directory"]
        self.label = RENDERER_LABEL.get(
            summary["recipe"]["renderer"], summary["recipe"]["renderer"]
        )
        self._renders = records.get(profile, "pairing_renders", arm=arm)

    @property
    def render_rows(self) -> np.ndarray:
        """The caption row of every render of the arm, in image order."""
        return self._renders["caption_row"]

    def position(self, caption_row: int) -> int | None:
        """The position of a caption's render in the arm's render set (None without a render)."""
        found = np.flatnonzero(self.render_rows == caption_row)
        return int(found[0]) if len(found) else None

    def renders(self, caption_rows: Iterable[int]) -> dict[int, Picture]:
        """The render of each caption row (the caption must be in the arm's render set)."""
        result: dict[int, Picture] = {}
        for row in dict.fromkeys(int(r) for r in caption_rows):
            position = self.position(row)
            if position is None or self.bank is None:
                raise BadInputError(
                    f"04_pairing/{self.arm}/renders.npz",
                    f"has no render of the caption {row}",
                    repair="Use a caption of the arm's render set",
                )
            file = f"{self.bank}/{picture_name(row)}"
            recorded = str(self._renders["sha256"][position])
            result[row] = self.pictures.picture(
                self.label, file, recorded, f"04_pairing/{self.arm}/renders"
            )
        return result

    def _caption_of(self, image_row: int) -> int:
        position = image_row - self.pool_size
        if not 0 <= position < len(self.render_rows):
            raise BadInputError(
                f"04_pairing/{self.arm}/pairs.npz",
                f"names the image row {image_row}, which is no picture of the arm's union pool",
                repair="Run stage 04 of the arm again",
            )
        return int(self.render_rows[position])

    def of_image_rows(self, image_rows: Sequence[int]) -> dict[int, Picture]:
        """The picture of each union image row of the arm's pairs."""
        sd = [row for row in image_rows if row < self.pool_size]
        rendered = {row: self._caption_of(row) for row in image_rows if row >= self.pool_size}
        sd_pictures = self.pictures.pool(sd)
        render_pictures = self.renders(rendered.values())
        return {
            row: sd_pictures[row] if row < self.pool_size else render_pictures[rendered[row]]
            for row in image_rows
        }
