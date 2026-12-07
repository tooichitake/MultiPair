"""The ``examples.csv`` table: its columns, how a row is made, how a pick is drawn and how the
SigLIP2 values of a render are read.

One row per thing a figure shows: a picture, a caption, a reference or a prediction. ``figure``
names the figure, ``example`` the number of the example within it, ``slot`` what the row is within
the example (the figures find their pictures and texts by figure, example and slot) and ``role``
whether it is a picture or a text.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .errors import BadInputError
from .outputs import Row
from .pictures import Picture

COLUMNS = (
    "figure",
    "example",
    "slot",
    "role",  # picture | caption | reference | prediction
    "source",  # the caption source whose records a training-pair row is drawn from
    "caption_row",  # the training caption (caption and pair figures), or the pair's caption
    "image_id",  # the benchmark image (test pictures and the texts of its example)
    "test_index",  # the position of the image in the benchmark's image table
    "text",
    "arm",  # the arm whose caption a prediction is
    "fit_seed",  # the training seed of the fit whose chosen window gave the prediction
    "marked_words",  # the words of a prediction the CHAIR record calls unsupported, ';'-joined
    "marked_spans",  # their character spans in the text, 'start-end', ';'-joined
    "picture_kind",  # SD (pool) | FLUX (render) | test
    "picture_file",
    "picture_sha256",
    "relation",  # own | related | sync | reused: how a picture belongs to the caption
    "outcome",  # win | failure: how a named test image is shown (the selected figure)
    "cider_margin",  # the registered CIDEr margin (x100) a named test image meets in every seed
    "cider_differences",  # its per-image CIDEr (x100), main arm minus SynC, per seed, ';'-joined
    "paired",  # 1 when the arm's pairs hold the picture for the caption, else 0
    "rank",  # the picture's rank among the caption's candidates
    "image_row",  # the union image row of the arm's pairs
    "siglip2",  # SigLIP2 cosine of the picture and the caption (render_gain.npz)
    "uses",  # captions that use the picture (SynC's most reused picture)
    "other_captions",  # of them, the ones the figure does not show
)
PICTURE = "picture"


def make_row(figure: str, example: int, slot: str, role: str, **values: Any) -> Row:
    """A row of ``examples.csv``: every column, the ones not given empty."""
    unknown = sorted(set(values) - set(COLUMNS))
    if unknown:
        raise ValueError(f"examples.csv has no column {unknown}")
    return dict.fromkeys(COLUMNS) | {
        "figure": figure,
        "example": example,
        "slot": slot,
        "role": role,
        **values,
    }


def picture_columns(picture: Picture) -> dict[str, str]:
    return {
        "picture_kind": picture.kind,
        "picture_file": picture.file,
        "picture_sha256": picture.sha256,
    }


def draw(pool: Sequence[int] | np.ndarray, seed: int, count: int, *, what: str) -> list[int]:
    """``count`` members of ``pool`` without replacement, drawn by ``default_rng(seed).choice``
    (the rule of the registered picks: nothing is chosen by hand or by a score)."""
    pool = np.asarray(pool)
    if len(pool) < count:
        raise BadInputError(
            "examples.json",
            f"{what} draws {count} from a pool of {len(pool)}",
            repair="Lower the count of the rule or use a larger pool",
        )
    return [int(value) for value in np.random.default_rng(seed).choice(pool, count, replace=False)]


def gain_at(gain: dict[str, np.ndarray], caption_row: int, arm: str) -> tuple[float, float]:
    """The SigLIP2 cosine of the caption's pool picture and of its render, read at the caption's
    row of ``render_gain.npz`` (the arm that renders every caption holds every caption)."""
    found = np.flatnonzero(gain["caption_row"] == caption_row)
    if len(found) != 1:
        raise BadInputError(
            f"04_pairing/{arm}/metrics/render_gain.npz",
            f"holds the caption {caption_row} {len(found)} times",
            repair="Run stage 04 of the arm again; the arm that renders every caption holds "
            "every caption once",
        )
    position = int(found[0])
    return float(gain["fit_sd"][position]), float(gain["fit_render"][position])
