"""COCO object mentions by how often the training captions mention the category.

The recall of the objects a caption should name depends on how common the object is in the
training captions: the rare ones are where a method's extra pictures could help. The categories are
grouped in bands by the share of training captions that mention them (``RARITY_BAND_EDGES``) and
the recall is read per band over the objects that at least ``CONSENSUS_REFERENCES`` references of
an image mention.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet

import numpy as np

from .concepts import mentioned_objects
from .word_lists import COCO_CATEGORIES

# The edges of the category-frequency bands, in shares of the training captions that mention a
# category (dimensionless, so they hold for any source): below 1 % (rare), 1 to 3 %, 3 to 10 % and
# 10 % or more (the commonest, "person" on COCO). A category on an edge belongs to the upper band.
RARITY_BAND_EDGES = (0.01, 0.03, 0.10)
# An object counts as in an image for the recall when at least this many of its references mention
# it (one reference may name what the others do not see).
CONSENSUS_REFERENCES = 2


def category_counts(texts: Iterable[str]) -> tuple[int, dict[str, int]]:
    """The number of captions and, for every COCO category, the captions that mention it (through
    the synonym list of ``concepts.mentioned_objects``)."""
    counts: Counter[str] = Counter()
    captions = 0
    for text in texts:
        counts.update(mentioned_objects(text))
        captions += 1
    return captions, {category: counts[category] for category in COCO_CATEGORIES}


def reference_object_counts(references: Sequence[Sequence[str]]) -> list[dict[str, int]]:
    """For every image, each COCO category its references mention and the number of its references
    that mention it (a category once per reference)."""
    return [
        dict(sorted(Counter(c for text in group for c in mentioned_objects(text)).items()))
        for group in references
    ]


def category_band(share: float) -> int:
    """The band of a category that ``share`` of the training captions mention: 0 is the rarest,
    ``len(RARITY_BAND_EDGES)`` the commonest."""
    return int(np.searchsorted(RARITY_BAND_EDGES, share, side="right"))


def recall_by_band(
    mentioned: Sequence[AbstractSet[str]],
    reference_counts: Sequence[Mapping[str, int]],
    training_share: Mapping[str, float],
) -> list[dict]:
    """The recall of the consensus objects (``CONSENSUS_REFERENCES`` or more references of the image
    mention them) by band of the object's category, one record per band, rarest first.

    ``mentioned`` holds the categories each prediction mentions, ``reference_counts`` the
    ``reference_object_counts`` of the same images, ``training_share`` the share of training
    captions that mention each category (a category it lacks is as rare as a share of 0). A band
    record holds the band's bounds (``lower`` inclusive, ``upper`` exclusive, null for the last),
    its ``categories``, the consensus ``instances`` (image x category), the ``hits`` among them (the
    prediction mentions the category) and the ``recall`` (null without an instance)."""
    bands = len(RARITY_BAND_EDGES) + 1
    instances, hits = [0] * bands, [0] * bands
    for found, counts in zip(mentioned, reference_counts, strict=True):
        for category, references in counts.items():
            if references >= CONSENSUS_REFERENCES:
                band = category_band(training_share.get(category, 0.0))
                instances[band] += 1
                hits[band] += category in found
    return [
        {
            "band": band,
            "lower": 0.0 if band == 0 else RARITY_BAND_EDGES[band - 1],
            "upper": None if band == bands - 1 else RARITY_BAND_EDGES[band],
            "categories": [
                c for c in COCO_CATEGORIES if category_band(training_share.get(c, 0.0)) == band
            ],
            "instances": instances[band],
            "hits": hits[band],
            "recall": hits[band] / instances[band] if instances[band] else None,
        }
        for band in range(bands)
    ]
