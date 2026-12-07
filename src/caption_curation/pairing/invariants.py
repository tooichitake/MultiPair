"""Invariants every pair set built by ``pairing.multi_image`` must meet.

Library code shared by the unit tests, the pairing stage's gate and the regression test: the checks
read the pairs, the candidate graph they came from and the construction, and return a named boolean
per check (``pair_invariants``) or stop with a repair hint (``require_invariants``). A check that
does not apply to the construction is absent from the result, not true. No (caption, picture) pair
is repeated, except by the construction ``one_image``, whose pairs are checked as the collapse of
distinct pairs (``collapse_invariants``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from ..utils.integrity import IntegrityError, require
from .construction import (
    FLOW_CONSTRUCTIONS,
    NUM_OTHER_PICTURES,
    ONE_IMAGE,
    PASSES_WITHOUT_OWN_PAIR,
    Construction,
)


def pair_invariants(
    pairs: Pairs,
    *,
    construction: Construction,
    image_count: int,
    collapsed_from: Pairs | None = None,
    **graph: Any,
) -> dict[str, bool]:
    """The named checks of the pairs of ``construction`` (``graph``: the keyword arguments of
    ``graph_invariants``).

    The pairs of ``one_image`` repeat the best pair of every caption, so they are not checked
    against the graph themselves: the pairs before the collapse (``collapsed_from``,
    ``PairingResult.collapsed_from``) meet every check of the method's construction, and
    ``collapse_invariants`` checks the collapse. For every other construction the pairs are
    distinct and are checked against the graph."""
    if construction != ONE_IMAGE:
        return graph_invariants(pairs, construction=construction, image_count=image_count, **graph)
    if collapsed_from is None:
        raise ValueError("The invariants of one_image need the pairs it collapsed")
    checks = graph_invariants(
        collapsed_from, construction=construction, image_count=image_count, **graph
    )
    return checks | collapse_invariants(
        pairs, collapsed_from, captions=len(graph["candidates"]), image_count=image_count
    )


def graph_invariants(
    pairs: Pairs,
    *,
    candidates: np.ndarray,
    score: np.ndarray,
    own: np.ndarray,
    min_score: float,
    cut_score: float,
    kept_rows: np.ndarray,
    construction: Construction,
    image_count: int,
    first_pairs: Pairs,
    pool_images: int,
    other_pictures: int = NUM_OTHER_PICTURES,
) -> dict[str, bool]:
    """The named checks of distinct ``pairs`` against the graph (``candidates``, ``score`` and the
    ``own`` mask of every caption, all ``[captions, K]``).

    ``kept_rows``: the captions SynC's pair count retained; ``first_pairs``: every pair of the
    first flow, for the exit rule (a caption left exactly when it had no candidate at the minimum
    score; ``argmax``: every caption stayed with its best candidate); ``pool_images``: images
    below it are SD pictures, so ``origin`` must equal ``image_row >= pool_images``.

    A candidate of -1 is padding: it is never a candidate, whatever its score or ``own`` flag.

    The rule of the other pictures is checked for the constructions with a flow: a kept caption has
    ``min(allowed candidates, other_pictures)`` other pictures (``other_pictures``: the flows of the
    other pictures the recipe ran, the method's ``NUM_OTHER_PICTURES`` unless it asks for fewer),
    and one without an own pair only ``min(allowed candidates, PASSES_WITHOUT_OWN_PAIR)`` of them
    (``captions_without_an_own_pair_have_one_other_picture_at_most``, and the captions with two
    other pictures all have an own pair: ``two_other_pictures_only_with_an_own_pair``)."""
    captions, width = candidates.shape
    score = np.asarray(score)
    score64 = score.astype(np.float64)  # the comparisons with the bounds are in float64
    valid = candidates >= 0
    checks: dict[str, bool] = {}
    try:
        pairs.validate(captions, image_count)
        checks["pairs_are_valid"] = True
    except IntegrityError:
        checks["pairs_are_valid"] = False
    rows = pairs.caption_row.astype(np.int64)
    ranks = pairs.rank.astype(np.int64)
    inside = bool(
        ((ranks >= 0) & (ranks < width)).all() and ((rows >= 0) & (rows < captions)).all()
    )
    if not inside:  # nothing below can index the graph
        return {**checks, "pairs_are_candidates_of_their_caption": False}
    checks["pairs_are_candidates_of_their_caption"] = bool(
        (candidates[rows, ranks] == pairs.image_row).all()
        and (score[rows, ranks].astype(np.float32) == pairs.score).all()
    )
    checks["origin_marks_the_renders"] = bool(
        np.array_equal(pairs.origin, (pairs.image_row >= pool_images).astype(pairs.origin.dtype))
    )
    reaches_the_cut = bool((pairs.score.astype(np.float64) >= cut_score).all())
    if construction in FLOW_CONSTRUCTIONS:
        checks["every_pair_reaches_the_cut_and_the_minimum_score"] = bool(
            reaches_the_cut and cut_score >= min_score
        )
    else:  # SynC's rule has no exit: its cut may lie below the reference's lowest kept score
        checks["every_pair_reaches_the_cut"] = reaches_the_cut
        checks["every_pair_is_its_captions_best_candidate"] = bool(
            np.array_equal(ranks, np.where(valid, score64, -np.inf).argmax(axis=1)[rows])
        )
    checks["pairs_belong_to_retained_captions"] = bool(np.isin(rows, kept_rows).all())
    checks["every_retained_caption_has_a_pair"] = bool(np.isin(kept_rows, rows).all())
    if construction in FLOW_CONSTRUCTIONS:
        checks |= _multi_image_checks(
            pairs,
            candidates=candidates,
            score64=score64,
            own=own,
            min_score=min_score,
            cut_score=cut_score,
            kept_rows=kept_rows,
            image_count=image_count,
            first_pairs=first_pairs,
            other_pictures=other_pictures,
        )
    else:
        checks["roles_match_the_construction"] = pairs.role is None
        checks["one_picture_per_caption"] = bool(len(np.unique(rows)) == len(rows))
    if construction in FLOW_CONSTRUCTIONS:
        left = np.ones(captions, dtype=bool)
        left[first_pairs.caption_row] = False
        checks["exit_only_without_a_candidate_at_the_minimum_score"] = bool(
            np.array_equal(left, ~(valid & (score64 >= min_score)).any(axis=1))
        )
    else:
        best = np.where(valid, score64, -np.inf)
        checks["every_caption_takes_its_best_candidate"] = bool(
            np.array_equal(first_pairs.caption_row, np.arange(captions))
            and np.array_equal(first_pairs.rank.astype(np.int64), best.argmax(axis=1))
        )
    return checks


def _multi_image_checks(
    pairs: Pairs,
    *,
    candidates: np.ndarray,
    score64: np.ndarray,
    own: np.ndarray,
    min_score: float,
    cut_score: float,
    kept_rows: np.ndarray,
    image_count: int,
    first_pairs: Pairs,
    other_pictures: int,
) -> dict[str, bool]:
    """The checks of the roles: own and other pairs, the number of other pictures of each kept
    caption and the own pairs at the cut."""
    captions = len(candidates)
    valid = candidates >= 0
    rows = pairs.caption_row.astype(np.int64)
    ranks = pairs.rank.astype(np.int64)
    if pairs.role is None:
        return {"roles_match_the_construction": False}
    role = pairs.role
    is_own = role == ROLE_OWN
    checks = {
        "roles_match_the_construction": bool(
            set(np.unique(role).tolist()) <= {ROLE_OWN, ROLE_OTHER}
        ),
        "own_pairs_are_own_candidates": bool(own[rows[is_own], ranks[is_own]].all()),
    }
    checks["own_pictures_repeat_only_as_first_flow_pairs"] = _own_pictures_once(
        pairs, is_own, first_pairs, own, kept_rows, image_count
    )
    checks["no_other_picture_is_an_own_picture"] = bool(
        not own[rows[~is_own], ranks[~is_own]].any()
    )
    other_rows, other_per_caption = np.unique(rows[~is_own], return_counts=True)
    # the other pictures a caption may have: all of them, but one for a caption without an own pair
    limit = np.full(captions, other_pictures, dtype=np.int64)
    owners = np.zeros(captions, dtype=bool)  # the captions with an own pair
    owners[rows[is_own]] = True
    limit[~owners] = PASSES_WITHOUT_OWN_PAIR
    checks["at_most_the_other_pictures_per_caption"] = bool(
        (other_per_caption <= limit[other_rows]).all()
    )
    # each pass of the other flow places a caption exactly when an allowed candidate is left (not
    # own, at the cut, not given by an earlier pass), so a kept caption has
    # min(allowed candidates, its limit) other pictures
    allowed = valid & ~own & (score64 >= cut_score) & (score64 >= min_score)
    expected = np.minimum(allowed[kept_rows].sum(axis=1), limit[kept_rows])
    actual = np.zeros(captions, dtype=np.int64)
    actual[other_rows] = other_per_caption
    checks["other_pass_covers_every_caption_with_an_allowed_candidate"] = bool(
        np.array_equal(actual[kept_rows], expected)
    )
    checks["captions_without_an_own_pair_have_one_other_picture_at_most"] = bool(
        (actual[~owners] <= PASSES_WITHOUT_OWN_PAIR).all()
    )
    checks["two_other_pictures_only_with_an_own_pair"] = bool(owners[actual >= 2].all())
    within = rows[1:] == rows[:-1]
    checks["own_pairs_come_first_within_a_caption"] = bool(
        (role[1:][within] >= role[:-1][within]).all()
    )
    reaching = own[kept_rows] & valid[kept_rows] & (score64[kept_rows] >= cut_score)
    checks["all_own_candidates_at_the_cut_are_pairs"] = bool(
        np.array_equal(
            np.unique(pairs.image_row[is_own]),
            np.unique(candidates[kept_rows][reaching]),
        )
    )
    return checks


def _own_pictures_once(
    pairs: Pairs,
    is_own: np.ndarray,
    first_pairs: Pairs,
    own: np.ndarray,
    kept_rows: np.ndarray,
    image_count: int,
) -> bool:
    """A kept caption's own first-flow pair is an own pair, and every other own pair has a picture
    that no other own pair and no first-flow pair uses (``multi_image.own_pairs``: a picture reaches
    one caption, however many captions share its text)."""
    kept = np.isin(first_pairs.caption_row, kept_rows)
    rows, ranks = first_pairs.caption_row[kept], first_pairs.rank[kept].astype(np.int64)
    forced = own[rows, ranks]  # the kept first-flow pairs whose picture is own
    first_keys = rows[forced].astype(np.int64) * image_count + first_pairs.image_row[kept][forced]
    keys = pairs.caption_row[is_own].astype(np.int64) * image_count + pairs.image_row[is_own]
    extra = pairs.image_row[is_own][~np.isin(keys, first_keys)]
    return bool(
        np.isin(first_keys, keys).all()
        and len(np.unique(extra)) == len(extra)
        and not np.isin(extra, first_pairs.image_row[kept][forced]).any()
    )


def collapse_invariants(
    pairs: Pairs, collapsed_from: Pairs, *, captions: int, image_count: int
) -> dict[str, bool]:
    """The checks of ``one_image``: ``pairs`` are ``collapsed_from`` with every pair replaced by the
    best pair of its caption.

    The pairs are valid with one picture per caption (``Pairs.validate`` with ``repeated``), the
    caption of every pair is unchanged (so every caption is sampled as often as before the
    collapse), every caption has exactly one distinct picture, and that picture is its best pair:
    the highest score, on equal scores an own picture before another caption's, then the lower
    image row (found here by running maxima and minima over each caption's pairs, not by the sort
    of ``passes.one_image_pairs``)."""
    checks: dict[str, bool] = {}
    try:
        pairs.validate(captions, image_count, repeated=True)
        checks["collapsed_pairs_are_valid"] = True
    except IntegrityError:
        checks["collapsed_pairs_are_valid"] = False
    rows = collapsed_from.caption_row.astype(np.int64)
    checks["collapse_keeps_the_caption_of_every_pair"] = bool(
        np.array_equal(pairs.caption_row, collapsed_from.caption_row)
    )
    keys = np.unique(pairs.caption_row.astype(np.int64) * max(image_count, 1) + pairs.image_row)
    checks["every_caption_has_one_picture"] = bool(len(keys) == len(np.unique(pairs.caption_row)))
    name = "every_pair_is_the_best_pair_of_its_caption"
    if len(rows) == 0 or collapsed_from.role is None or pairs.role is None:
        return {**checks, name: False}
    starts = np.flatnonzero(np.concatenate([[True], rows[1:] != rows[:-1]]))
    group = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(rows))))
    score = collapsed_from.score.astype(np.float64)
    top = score == np.maximum.reduceat(score, starts)[group]  # the best score of the caption
    role = np.where(top, collapsed_from.role, np.iinfo(np.int8).max)
    top &= collapsed_from.role == np.minimum.reduceat(role, starts)[group]  # own before other
    image = np.where(top, collapsed_from.image_row, np.iinfo(np.int64).max)
    top &= collapsed_from.image_row == np.minimum.reduceat(image, starts)[group]
    best = np.flatnonzero(top)  # one pair per caption when the pictures of a caption differ
    if len(best) != len(starts):
        return {**checks, name: False}
    expected = collapsed_from.subset(best[group])
    checks[name] = all(
        np.array_equal(getattr(pairs, column), getattr(expected, column))
        for column in ("caption_row", "image_row", "rank", "score", "origin", "role")
    )
    return checks


def require_invariants(pairs: Pairs, **graph: Any) -> dict[str, bool]:
    """``pair_invariants`` or an ``IntegrityError`` naming every check that failed."""
    checks = pair_invariants(pairs, **graph)
    failed = [name for name, passed in checks.items() if not passed]
    require(
        not failed,
        "The pairs break their invariants: " + ", ".join(failed),
        repair="Delete the arm's pairing directory and rerun the stage; report it if it recurs",
    )
    return checks
