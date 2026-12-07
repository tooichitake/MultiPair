"""The passes of a construction on the union candidate graph: who is a caption's own picture, the
independent argmax, the best-pairs cut, the own pairs, the other pairs and the collapse of a
caption's pairs to its best pair.

Pure functions of arrays (``pairing.multi_image`` wires them into ``build_pairs``). ``candidates``
``[captions, K]`` are union image rows (-1 = padding), ``score`` ``[captions, K]`` the registered
round-trip scores; a picture is *own* to a caption when it was drawn from the caption's own text
(``own_mask``). Scores are compared with ``min_score`` and ``cut_score`` in float64, which is
exact for float32 scores and thresholds that are float32 values held as floats.
"""

from __future__ import annotations

import numpy as np

from ..assignment.masked_flow import MaskedFlow
from ..data.pairs import Pairs
from ..utils.integrity import require
from .construction import NUM_OTHER_PICTURES, PASSES_WITHOUT_OWN_PAIR

# The price of leaving in the flows: it only has to exceed any pair cost plus reuse penalty (a pair
# costs at most about 1, the reuse penalty w * ln(uses) + 1 stays far below 50), so that a caption
# leaves exactly when it has no candidate at or above ``min_score``. Not a setting.
EXIT_COST = 50.0


def own_mask(
    candidates: np.ndarray, drawn_for: np.ndarray, caption_group: np.ndarray
) -> np.ndarray:
    """``[captions, K]`` bool: the candidate picture was drawn from the caption's own text, that
    is from a caption with exactly the same text (a duplicated caption shares its pictures).

    ``drawn_for[image]`` is the caption row a picture was drawn for (-1: none; the SD picture of
    caption r is image r), ``caption_group[row]`` the id of the caption's exact text. Row i of
    ``candidates`` belongs to caption i."""
    candidates = np.asarray(candidates, dtype=np.int64)
    owner = np.asarray(drawn_for, dtype=np.int64)[np.maximum(candidates, 0)]
    owner[candidates < 0] = -1
    group = np.asarray(caption_group)
    rows = np.arange(len(candidates))
    return (owner >= 0) & (group[np.maximum(owner, 0)] == group[rows][:, None])


def keep_best(pair_score: np.ndarray, keep_count: int) -> tuple[np.ndarray, float]:
    """Positions (ascending) of the ``keep_count`` best pairs and the lowest kept score, the cut:
    SynC's retention. The order is stable, so equal scores keep the earlier pair (the lower
    caption row)."""
    require(
        1 <= keep_count <= len(pair_score),
        f"Cannot keep {keep_count} of {len(pair_score)} first-flow pairs",
        repair="Fewer captions reach the minimum score than the reference keeps: lower the keep "
        "share or the minimum score",
    )
    order = np.argsort(-np.asarray(pair_score), kind="stable")
    return np.sort(order[:keep_count]), float(pair_score[order[keep_count - 1]])


def argmax_pairs(candidates: np.ndarray, score: np.ndarray, pool_images: int) -> Pairs:
    """SynC's independent argmax over the union pool: every caption takes its best round-trip
    candidate, the lowest rank on equal scores (``np.argmax``, as ``retrieval.sync``). No flow, no
    reuse penalty, no exit: every caption stays, and padding (-1) is never a candidate."""
    valid = candidates >= 0
    require(
        bool(valid.any(axis=1).all()),
        "A caption has no candidate picture",
        repair="Check the candidate graph",
    )
    require(
        bool(np.isfinite(score[valid]).all()),
        "Round-trip scores must be finite",
        repair="Recompute them",
    )
    ranks = np.where(valid, score, -np.inf).argmax(axis=1)
    rows = np.arange(len(candidates))
    images = candidates[rows, ranks]
    return Pairs(
        rows.astype(np.int32),
        images,
        ranks.astype(np.int16),
        score[rows, ranks].astype(np.float32),
        (images >= pool_images).astype(np.int8),
    )


def own_pairs(
    candidates: np.ndarray,
    score: np.ndarray,
    own: np.ndarray,
    cut_score: float,
    is_source: np.ndarray,
    is_first: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Row and rank of the own pairs: every own candidate scoring at least ``cut_score``, with a
    picture given to one caption only (rows ascending, then rank).

    Captions with exactly the same text list the same own pictures, so a group of g such
    captions would hand each of them every own picture of the group: g times the same
    text-picture pairs (CC3M: 12.8 % of the captions have a duplicate text). The rule that stops
    it: a caption's own first-flow pair (``is_first``, a rank per kept caption) always stays,
    which keeps every kept caption covered; any other own picture is a pair of exactly one
    caption, the one it was drawn for (``is_source``) when that one lists it at the cut and is
    kept, otherwise the lowest kept caption row that does, and none at all when a first-flow pair
    already uses the picture. A group therefore yields at most its distinct own pictures plus its
    first-flow pairs, not g times as many. With distinct texts a picture is own to a single
    caption and nothing changes. The pictures of twin captions stay *own* for the other pass
    (``own_mask``): they are never another caption's picture.
    """
    rows, ranks = np.nonzero(np.asarray(own) & (np.asarray(score, dtype=np.float64) >= cut_score))
    images = np.asarray(candidates)[rows, ranks]
    forced = np.asarray(is_first)[rows, ranks]
    free = ~forced & ~np.isin(images, images[forced])
    positions = np.flatnonzero(free)
    not_source = ~np.asarray(is_source)[rows[positions], ranks[positions]]
    # per picture: its source, then the lowest row (lexsort sorts by its last key first)
    order = positions[np.lexsort((rows[positions], not_source, images[positions]))]
    first = np.ones(len(order), dtype=bool)
    first[1:] = images[order][1:] != images[order][:-1]
    keep = np.sort(np.concatenate([np.flatnonzero(forced), order[first]]))
    return rows[keep], ranks[keep]


def other_candidates(
    candidates: np.ndarray, score: np.ndarray, own: np.ndarray, cut_score: float
) -> np.ndarray:
    """``[captions, K]`` bool: the candidates a pass of the other pictures may take before any pass
    has given one: a picture (not padding) that is not own and scores at least ``cut_score``. The
    comparison is in float64, which is exact for float32 scores."""
    score = np.asarray(score, dtype=np.float64)
    return (np.asarray(candidates) >= 0) & ~np.asarray(own) & (score >= cut_score)


def other_pairs(
    candidates: np.ndarray,
    score: np.ndarray,
    own: np.ndarray,
    cut_score: float,
    reuse_weight: float,
    image_count: int,
    first_pass_only: np.ndarray,
    other_pictures: int = NUM_OTHER_PICTURES,
) -> tuple[np.ndarray, np.ndarray]:
    """Row and rank of the other pictures: ``other_pictures`` flows at ``reuse_weight``, each
    over what is neither own, nor given by an earlier pass, nor below ``cut_score``. The arrays
    are those of the kept captions; a caption may have no other picture. The pairs come pass by
    pass, and a pass reads only the passes before it (every pass counts picture use from zero), so
    fewer passes give the leading part of the pairs of more.

    ``first_pass_only`` ``[captions]`` bool: a flagged caption (the kept captions without an own
    pair) takes part in the first ``PASSES_WITHOUT_OWN_PAIR`` passes only. From the next pass on
    it has no arc at all, so it leaves that flow like a caption without an allowed candidate, and
    the others are placed over the candidates they would have had."""
    score = np.asarray(score, dtype=np.float64)
    first_pass_only = np.asarray(first_pass_only, dtype=bool)
    require(
        first_pass_only.shape == (len(score),),
        "first_pass_only must hold one flag per caption of the arrays",
        repair="Pass the flags of the kept captions' rows",
    )
    open_candidates = other_candidates(candidates, score, own, cut_score)
    used = np.zeros(score.shape, dtype=bool)
    rows, ranks = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for number in range(other_pictures):
        allowed = open_candidates & ~used
        if number >= PASSES_WITHOUT_OWN_PAIR:
            allowed &= ~first_pass_only[:, None]
        flow = MaskedFlow(candidates, score, allowed, image_count, exit_cost=EXIT_COST)
        placed = flow.solve(reuse_weight)
        got = np.flatnonzero(placed.ranks >= 0)
        used[got, placed.ranks[got]] = True
        rows.append(got)
        ranks.append(placed.ranks[got])
    return np.concatenate(rows), np.concatenate(ranks)


def one_image_pairs(pairs: Pairs) -> Pairs:
    """Every pair replaced by the best pair of its caption: the one with the highest round-trip
    score, on equal scores an own picture before a picture of another caption, then the lower image
    row. The result has the rows of ``pairs`` (a caption's pairs together, the captions ascending):
    a caption with k pairs has its best pair k times, so the captions and the number of pairs of
    each are unchanged and every caption has one picture."""
    require(
        pairs.role is not None,
        "The pairs to collapse have no roles",
        repair="Collapse the pairs of a construction with own and other pictures",
    )
    rows = pairs.caption_row
    # lexsort sorts by its last key first: the caption, the score descending, own (1) before other
    # (2), the image row
    order = np.lexsort((pairs.image_row, pairs.role, -pairs.score.astype(np.float64), rows))
    first = np.ones(len(order), dtype=bool)  # the best pair of each caption, captions ascending
    first[1:] = rows[order][1:] != rows[order][:-1]
    _, caption_index = np.unique(rows, return_inverse=True)  # [pairs] -> position of its caption
    return pairs.subset(order[first][caption_index])
