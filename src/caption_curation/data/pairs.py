"""Training pairs of a method: ``pairs.npz`` columns, one row per retained pair.

    caption_row  int32   training caption row (ascending)
    image_row    int64   row in the method's image index (pool images, then its generated images)
    rank         int16   flow/SynC candidate rank of the pair (-1 when not from the candidate graph)
    score        float32 round-trip score of the pair (NaN when unknown, e.g. generated images)
    origin       int8    0 SD pool picture, 1 render
    role         int8    optional: 1 the caption's own picture, 2 a picture of another caption

An arm that gives every caption one picture has no ``role`` column and no repeated caption row (the
layout of ``pcmnet``, ``sync`` and ``flow``). An arm that may give a caption several pictures
(own picture plus another caption's, ``pairing.multi_image``) has the column, lists a caption's
pairs next to each other and never repeats a (caption, picture) pair. The one exception is the
construction ``one_image``: a caption's pairs are one pair repeated (as many rows as the caption
has pairs in the method, one picture), and nothing else may repeat a pair.

IDs are not repeated here: the caption and image tables of the prepare stage (and the render bank's
tables) map rows to IDs. About 7.6 MB for 542k pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.integrity import require
from ..utils.io import load_npz, save_npz

SD_PICTURE, RENDER = 0, 1  # values of the ``origin`` column
ROLE_OWN, ROLE_OTHER = 1, 2


@dataclass(frozen=True)
class Pairs:
    caption_row: np.ndarray
    image_row: np.ndarray
    rank: np.ndarray
    score: np.ndarray
    origin: np.ndarray
    role: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.caption_row)

    @classmethod
    def from_assignment(
        cls,
        image_rows: np.ndarray,
        ranks: np.ndarray,
        scores: np.ndarray,
        keep: np.ndarray | None = None,
    ) -> Pairs:
        """Pairs of a hard assignment over all captions (``keep``: optional caption-row subset)."""
        rows = (
            np.flatnonzero(np.asarray(image_rows) >= 0)
            if keep is None
            else np.sort(np.asarray(keep))
        )
        return cls(
            rows.astype(np.int32),
            np.asarray(image_rows)[rows].astype(np.int64),
            np.asarray(ranks)[rows].astype(np.int16),
            np.asarray(scores)[rows].astype(np.float32),
            np.zeros(len(rows), dtype=np.int8),
        )

    def subset(self, positions: np.ndarray) -> Pairs:
        """The pairs at ``positions`` (an index array or a boolean mask over the rows)."""
        return Pairs(
            self.caption_row[positions],
            self.image_row[positions],
            self.rank[positions],
            self.score[positions],
            self.origin[positions],
            None if self.role is None else self.role[positions],
        )

    def validate(self, caption_count: int, image_count: int, *, repeated: bool = False) -> None:
        """Stop on pairs that break the layout. ``repeated`` is the layout of the construction
        ``one_image`` (``MethodSpec.repeats_pairs``): the pairs of a caption all hold the same
        picture, where every other arm with several pairs per caption holds no picture twice."""
        columns = (self.caption_row, self.image_row, self.rank, self.score, self.origin)
        if self.role is not None:
            columns = (*columns, self.role)
        require(
            len(set(map(len, columns))) == 1,
            "Pair columns have different lengths",
            repair="Rewrite pairs.npz",
        )
        steps = np.diff(self.caption_row)
        if self.role is None:
            require(
                bool(np.all(steps > 0)),
                "Pair caption rows must be unique and ascending",
                repair="Rewrite pairs.npz",
            )
        else:
            require(
                bool(np.all(steps >= 0)),
                "Pair caption rows must be ascending",
                repair="Rewrite pairs.npz",
            )
            require(
                bool(np.isin(self.role, (ROLE_OWN, ROLE_OTHER)).all()),
                "A pair role is neither 1 (own picture) nor 2 (another caption's picture)",
                repair="Rewrite pairs.npz",
            )
            if repeated:  # the pairs of one caption: one pair, as often as the caption is listed
                same = steps == 0
                require(
                    all(bool(np.all(col[1:][same] == col[:-1][same])) for col in columns[1:]),
                    "A caption of a one-picture arm has two different pairs",
                    repair="Rewrite pairs.npz",
                )
            elif bool(np.any(steps == 0)):  # several pairs of one caption: no picture twice
                key = self.caption_row.astype(np.int64) * max(image_count, 1) + self.image_row
                require(
                    len(np.unique(key)) == len(key),
                    "A caption has the same picture in two pairs",
                    repair="Rewrite pairs.npz",
                )
        require(
            len(self) == 0
            or (int(self.caption_row.min()) >= 0 and int(self.caption_row.max()) < caption_count),
            "A pair caption row is outside the caption table",
            repair="Rewrite pairs.npz",
        )
        require(
            len(self) == 0
            or (int(self.image_row.min()) >= 0 and int(self.image_row.max()) < image_count),
            "A pair image row is outside the method's image index",
            repair="Rewrite pairs.npz",
        )

    def save(self, path: Path) -> Path:
        columns = {
            "caption_row": self.caption_row,
            "image_row": self.image_row,
            "rank": self.rank,
            "score": self.score,
            "origin": self.origin,
        }
        if self.role is not None:
            columns["role"] = self.role
        return save_npz(path, compressed=True, **columns)  # read whole by ``load``: 0.3 of the size

    @classmethod
    def load(cls, path: Path) -> Pairs:
        arrays = load_npz(path)
        return cls(
            arrays["caption_row"],
            arrays["image_row"],
            arrays["rank"],
            arrays["score"],
            arrays["origin"],
            arrays.get("role"),
        )


# --------------------------------------------------------------------------------------------------
# How many pairs SynC keeps
# --------------------------------------------------------------------------------------------------


def kept_count(num_items: int, keep_share: float) -> int:
    """``int(num_items * keep_share)``, the rounding rule of SynC's own code (a floor): 488,160 of
    the 542,401 COCO captions at 0.9, 180,000 of a 200,000-caption source. It is kept exactly, not
    rounded to nearest, because the arms must have SynC's pair count; one function, so SynC's
    count and the pairing's never differ."""
    return int(num_items * keep_share)
