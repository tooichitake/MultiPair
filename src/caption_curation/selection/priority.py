"""The priority render set: the ``priority`` selector of the main arm.

The learned order of stage 03 stays the only ranking; the rule says which captions it serves first.
The render set of ``share`` of the captions is the first ``num_renders`` rows of this priority
order, a caption once, the learned order inside every group:

1. the pilot, ascending (always rendered);
2. the poorly matched group: the first ``round(poor_match_share x captions)`` captions of the
   learned order (pilot removed) that are in the poorly matched pool, the
   ``round(poor_match_pool_share x captions)`` captions whose best SD round-trip score is lowest, so
   that the captions the SD pool serves worst are rendered whatever their text looks like;
3. the long captions: the captions whose text has at least ``min_words`` words, where
   ``min_words`` is the largest count that still leaves ``share`` of the captions in the class (the
   class share is the render share, there is no second knob); a picture drawn for another caption
   rarely shows the detail a long caption asks for.

The long class holds at least the render share of the captions, so the pilot, the poorly matched
group and the long captions always fill the count; a set that does not fill it stops with a repair
hint.

Pure functions of arrays and texts: this module reads no file and no run directory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..data.pairs import kept_count
from ..utils.integrity import require
from .pilot import check_pilot

# The groups of a priority render set, in priority order (the fields of ``PrioritySelection``).
PRIORITY_GROUPS = ("pilot", "poor_match", "long_captions")


@dataclass(frozen=True)
class PrioritySelection:
    """A priority render set: the rows of each group (``int64`` caption rows, disjoint, together
    ``num_renders``; a group that the count cuts is a prefix of the full group and the groups after
    it are empty) and what they were made from."""

    pilot: np.ndarray  # [P] ascending
    poor_match: np.ndarray  # [<= poor_match_count] in the learned order
    long_captions: np.ndarray  # in the learned order
    is_long: np.ndarray  # [N] bool: the long-caption class
    min_words: int  # the class is the captions of at least this many words
    in_poor_match_pool: np.ndarray  # [N] bool
    poor_match_count: int  # the size the poorly matched group is asked for

    @property
    def rows(self) -> np.ndarray:
        """``[num_renders]`` caption rows in priority order: the image numbering of the renders. A
        smaller ``num_renders`` gives a prefix of a larger one for the same class."""
        return np.concatenate([getattr(self, group) for group in PRIORITY_GROUPS])

    def sizes(self) -> dict[str, int]:
        return {group: len(getattr(self, group)) for group in PRIORITY_GROUPS}


def long_caption_class(texts: Sequence[str], share: float) -> tuple[int, np.ndarray]:
    """``(min_words, [N] bool)``: the class of the captions of at least ``min_words`` words, where
    ``min_words`` is the largest ``k`` for which at least ``share`` of the captions have ``k``
    words or more. The count is ``len(text.split())``: runs of whitespace separate words, nothing
    is lower-cased or stripped. The class holds at least ``share`` of the captions."""
    words = np.array([len(text.split()) for text in texts], dtype=np.int64)  # [N]
    require(
        len(words) > 0 and 0.0 < share <= 1.0,
        f"A class of {share} of {len(words)} captions cannot be formed",
        repair="Give the arm a share in (0, 1] and a source with captions",
    )
    at_least = np.cumsum(np.bincount(words)[::-1])[::-1] / len(words)  # [max + 1], share of >= k
    fits = np.flatnonzero(at_least[1:] >= share) + 1  # k = 1 ...
    require(
        len(fits) > 0,
        f"Fewer than {share:.0%} of the captions have a word at all, so no word count makes "
        "the long-caption class",
        repair="Check the caption texts of the source",
    )
    min_words = int(fits.max())
    return min_words, words >= min_words


def poor_match_pool(best_round_trip: np.ndarray, pool_share: float) -> np.ndarray:
    """``[N]`` bool: the ``round(pool_share x N)`` captions with the lowest best SD round-trip
    score, the captions the SD pool serves worst. ``best_round_trip`` is ``[N]``, one finite score
    per caption; captions with equal scores are taken in row order."""
    best_round_trip = np.asarray(best_round_trip)
    require(
        best_round_trip.ndim == 1 and len(best_round_trip) > 0,
        "The poorly matched pool needs one best round-trip score per caption",
        repair="Pass the best score of every caption of the source",
    )
    require(
        bool(np.isfinite(best_round_trip).all()),
        "A best round-trip score is not finite",
        repair="Recompute the round-trip scores of stage 02",
    )
    order = np.argsort(best_round_trip, kind="stable")  # [N], the poorest-served first
    count = round(pool_share * len(order))
    require(
        0 <= count <= len(order),
        f"A poorly matched pool of {pool_share} of the {len(order)} captions does not fit",
        repair="Set selection.poor_match_pool_share within [0, 1]",
    )
    flags = np.zeros(len(order), dtype=bool)
    flags[order[:count]] = True
    return flags


def priority_selection(
    order: np.ndarray,
    pilot_rows: np.ndarray,
    texts: Sequence[str],
    best_round_trip: np.ndarray,
    *,
    share: float,
    poor_match_share: float,
    poor_match_pool_share: float,
) -> PrioritySelection:
    """The priority render set of ``share`` of the captions.

    ``order`` is ``[N]``, the learned order (best first, a permutation of the caption rows);
    ``pilot_rows`` the ``[P]`` pilot of stage 03; ``texts`` the ``N`` caption texts and
    ``best_round_trip`` ``[N]`` the best SD round-trip score of every caption."""
    order = np.asarray(order)
    num_captions = len(order)
    require(
        len(texts) == num_captions and np.shape(best_round_trip) == (num_captions,),
        "The texts and the best round-trip scores must cover the captions of the ranking",
        repair="Compute them for the captions the ranking covers",
    )
    num_renders = kept_count(num_captions, share)
    pilot_rows = np.sort(np.asarray(pilot_rows, dtype=np.int64))
    check_pilot(pilot_rows, num_captions, num_renders)
    poor_match_count = round(poor_match_share * num_captions)
    require(
        0 <= poor_match_count <= num_captions,
        f"A poorly matched group of {poor_match_share} of the {num_captions} captions does not fit",
        repair="Set selection.poor_match_share within [0, 1]",
    )
    min_words, is_long = long_caption_class(texts, share)
    in_pool = poor_match_pool(best_round_trip, poor_match_pool_share)
    is_pilot = np.zeros(num_captions, dtype=bool)
    is_pilot[pilot_rows] = True
    # [N - P]: the learned order without the pilot
    others = order[~is_pilot[order]].astype(np.int64)
    # [N - P]: the group of every other caption, 0 the poorly matched group, 1 long, 2 neither
    # (never taken)
    group = np.where(is_long[others], 1, 2)
    group[np.flatnonzero(in_pool[others])[:poor_match_count]] = 0
    by_group = np.argsort(group, kind="stable")[
        : num_renders - len(pilot_rows)
    ]  # learned order kept
    taken, taken_group = others[by_group], group[by_group]
    require(
        bool((taken_group < 2).all()),
        "The pilot, the poorly matched group and the long captions do not fill the render count",
        repair="Check that the long-caption class holds at least the render share of the captions",
    )
    selection = PrioritySelection(
        pilot=pilot_rows,
        poor_match=taken[taken_group == 0],
        long_captions=taken[taken_group == 1],
        is_long=is_long,
        min_words=min_words,
        in_poor_match_pool=in_pool,
        poor_match_count=poor_match_count,
    )
    chosen = selection.rows
    require(
        len(np.unique(chosen)) == num_renders == len(chosen),
        "The selection does not hold exactly num_renders distinct captions",
        repair="Check that the ranking is a permutation of all caption rows",
    )
    return selection
