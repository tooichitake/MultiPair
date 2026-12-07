"""The diversity block of an arm's training pairs, computed from the pairs and the captions alone:
no model, no picture file is opened.

It answers "how varied is what the captioner is trained on": how many distinct pictures the pairs
use and how evenly (unique and effective pictures, the most reused picture), how many pictures a
caption gets, how many pairs show a render, and how far the word and concept distribution of the
captions that keep a pair moved from the source captions (Jensen-Shannon divergence; 0 when every
caption is kept). The reuse and divergence functions are those of the stage-02 data metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..data.pairs import RENDER, ROLE_OWN, Pairs
from .concepts import TermMatrix
from .pair_quality import concept_js_by_kind, term_retention
from .reuse import reuse_statistics


@dataclass(frozen=True)
class Diversity:
    """Counts and shares of one set of pairs.

    ``reuse`` is ``ReuseStatistics.summary()`` (unique and effective pictures, max reuse, Gini,
    top shares), ``words`` / ``concepts`` are ``term_retention`` (types kept, ``js_to_source``);
    ``concepts`` and ``concept_js_by_kind`` are None without a concept matrix."""

    pairs: int
    captions: int
    captions_with_pairs: int
    pictures_per_caption: dict[str, int]  # number of pictures -> number of captions
    mean_pictures_per_caption: float
    unique_pictures: int
    unique_sd_pictures: int
    unique_render_pictures: int
    render_pair_share: float
    own_pair_share: float | None  # None: the pairs have no role column
    reuse: dict[str, Any]
    reuse_histogram: dict[str, int]  # pairs per picture -> pictures
    words: dict[str, Any]
    concepts: dict[str, Any] | None
    concept_js_by_kind: dict[str, float | None] | None

    def to_record(self) -> dict[str, Any]:
        """The JSON-ready form."""
        return asdict(self)


def diversity(
    pairs: Pairs,
    *,
    num_captions: int,
    num_images: int,
    words: TermMatrix,
    concepts: TermMatrix | None = None,
) -> Diversity:
    """The diversity block of ``pairs`` over a source of ``num_captions`` captions and an image
    index of ``num_images`` pictures (pool and renders). ``words`` and ``concepts`` have one row
    per caption."""
    if not len(pairs):
        raise ValueError("A pairing without pairs has no diversity block")
    reuse = reuse_statistics(pairs.image_row, num_images=num_images)
    rows, per_caption = np.unique(pairs.caption_row, return_counts=True)
    sizes, size_counts = np.unique(per_caption, return_counts=True)
    is_render = pairs.origin == RENDER
    return Diversity(
        pairs=len(pairs),
        captions=num_captions,
        captions_with_pairs=len(rows),
        pictures_per_caption={
            str(size): int(count) for size, count in zip(sizes, size_counts, strict=True)
        },
        mean_pictures_per_caption=float(per_caption.mean()),
        unique_pictures=reuse.unique_images,
        unique_sd_pictures=len(np.unique(pairs.image_row[~is_render])),
        unique_render_pictures=len(np.unique(pairs.image_row[is_render])),
        render_pair_share=float(is_render.mean()),
        own_pair_share=None if pairs.role is None else float((pairs.role == ROLE_OWN).mean()),
        reuse=reuse.summary(),
        reuse_histogram=reuse.histogram_dict(),
        words=term_retention(words, pairs.caption_row),
        concepts=None if concepts is None else term_retention(concepts, pairs.caption_row),
        concept_js_by_kind=(
            None if concepts is None else concept_js_by_kind(concepts, pairs.caption_row)
        ),
    )
