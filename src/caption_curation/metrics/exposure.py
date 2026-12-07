"""How often the captions of a training set are seen: the kept captions grouped by the number of
pictures they have.

Training draws pairs uniformly, so a caption with several pictures is seen more often than a
caption with one. ``exposure_by_pictures`` counts, for every number of pictures a kept caption has,
the captions, the training samples (pairs) they give and, among the captions, those of the long
class (a registered class of captions, the same for every arm that is compared).
"""

from __future__ import annotations

import numpy as np


def exposure_by_pictures(
    caption_row: np.ndarray, *, num_captions: int, long_caption: np.ndarray, min_words: int
) -> list[dict]:
    """One row per number of pictures a kept caption has, ascending.

    ``caption_row`` ``[pairs]`` is the caption of every pair (a caption has as many pictures as
    pairs, except under the construction ``one_image``, whose pairs of a caption repeat one picture:
    the rows then group the captions by their number of samples); ``long_caption``
    ``[num_captions]`` bool marks the long class, the captions of at least ``min_words`` words
    (recorded in every row, so a row says what its long class is). A row holds
    the number of pictures per caption, the captions with that many (``captions``), their share of
    the kept captions, the training samples they give (``samples`` = pictures x captions), its
    share of all samples, and the captions of the long class among them (``long_captions``) with
    their share of the row's captions."""
    long_caption = np.asarray(long_caption, dtype=bool)
    if long_caption.shape != (num_captions,):
        raise ValueError(f"long_caption must have one flag per caption, got {long_caption.shape}")
    pictures = np.bincount(np.asarray(caption_row, dtype=np.int64), minlength=num_captions)
    if len(pictures) != num_captions:
        raise ValueError(f"A pair names a caption row outside the {num_captions} captions")
    kept = int((pictures > 0).sum())  # [num_captions] -> captions with a pair
    samples = int(pictures.sum())
    rows = []
    for count in np.unique(pictures[pictures > 0]):
        group = pictures == count
        captions = int(group.sum())
        long = int((group & long_caption).sum())
        rows.append(
            {
                "pictures_per_caption": int(count),
                "captions": captions,
                "share_of_kept_captions": captions / kept,
                "samples": int(count) * captions,
                "share_of_samples": int(count) * captions / samples,
                "long_caption_min_words": min_words,
                "long_captions": long,
                "share_long_captions": long / captions,
            }
        )
    return rows
