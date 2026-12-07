"""Own pictures plus pictures of other captions: the pair construction of the method.

Library code of the pairing stage: pure functions on arrays and the assignment settings, no run
directory (the passes themselves are in ``pairing.passes``). The candidate graph is the SynC front
end over the union pool (the SD picture of every caption, then the renders of the selected
captions): ``candidates`` ``[captions, K]`` union image rows, ``score`` ``[captions, K]`` the
registered round-trip scores. A picture is *own* to a caption when it was drawn from the caption's
own text (``own`` ``[captions, K]``, ``passes.own_mask``; the stage computes it once for the build
and for the invariants).

1. First flow. The exact flow of the registered cost over the candidates at or above ``min_score``
   (the lowest score SynC keeps on the SD pool): a caption without such a candidate leaves
   (``MaskedFlow``), the reuse weight is the registered Kneedle weight of this very graph
   (``assignment.weight_record.knee_search``), and every solve is certified optimal. The
   construction ``multi_image_no_reuse`` fixes the weight at ``NO_REUSE_WEIGHT`` instead and
   searches nothing.
2. Keep. Only the ``keep_count`` best first-flow pairs stay (SynC's count): ties go to the lower
   caption row. The lowest kept score is the ``cut_score``.
3. Own. Every own picture of a kept caption that is in its Top-K and scores at least ``cut_score``,
   a picture for one caption only (``passes.own_pairs``: captions with the same text do not each
   take the whole group's pictures).
4. Other. ``other_pictures`` more flows over the kept captions with the same weight (the method's
   ``NUM_OTHER_PICTURES``; a recipe may ask for fewer), in which a caption may only take a picture
   that is not own to it, not what an earlier pass gave and not below the cut (so never below
   ``min_score``); a caption without one has no other picture. A kept caption without an own pair
   takes part in the first ``PASSES_WITHOUT_OWN_PAIR`` passes only. The reuse penalty of these
   passes is essential: without it the other pictures crowd onto a few images.

The construction ``argmax`` replaces the first flow by SynC's independent argmax over the same
union pool (no flow, no reuse weight, no exit), keeps SynC's count of the best pairs and adds
nothing. The construction ``one_image`` runs steps 1 to 4 and then replaces every pair by the best
pair of its caption (``passes.one_image_pairs``): as many pairs of every caption, one picture each.

Scores are float32 throughout, the dtype of the stored candidate graph and of the pair files: the
inputs are cast once on entry, so every comparison with ``min_score`` and ``cut_score`` (a float32
value held as a float) is exact, whatever dtype the caller scored in. A graph may hold padding
(-1, score ignored); padding is never a candidate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..assignment.flow import COST_SCALE, RANK_TIE_BREAK
from ..assignment.knee import TradeoffPoint
from ..assignment.masked_flow import MaskedFlow
from ..assignment.weight_record import graph_fingerprint, knee_search
from ..data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from ..utils.integrity import require
from .construction import (
    CONSTRUCTIONS,
    FLOW_CONSTRUCTIONS,
    MULTI_IMAGE_NO_REUSE,
    NO_REUSE_WEIGHT,
    NUM_OTHER_PICTURES,
    ONE_IMAGE,
    Construction,
)
from .passes import EXIT_COST, argmax_pairs, keep_best, one_image_pairs, other_pairs, own_pairs
from .result import PairingResult, summarize


def first_flow(
    candidates: np.ndarray,
    score: np.ndarray,
    pool_images: int,
    image_count: int,
    *,
    min_score: float,
    reuse_weight: float | None = None,
    tradeoff: Path | None = None,
) -> tuple[Pairs, float, list[TradeoffPoint]]:
    """The exact flow over the candidates scoring at least ``min_score``: the pairs of the
    captions that stayed (a caption without such a candidate leaves), the reuse weight and the
    solved points of the weight search.

    A ``reuse_weight`` of ``None`` is the Kneedle weight searched on this graph (the search is
    recorded under ``tradeoff`` when given and resumed only on this very graph); a given weight is
    solved once and the list of points is empty."""
    score = np.asarray(score, dtype=np.float64)  # every comparison with the bounds is in float64
    allowed = score >= min_score
    flow = MaskedFlow(candidates, score, allowed, image_count, exit_cost=EXIT_COST)
    if reuse_weight is None:
        fingerprint = None
        if tradeoff is not None:
            fingerprint = graph_fingerprint(
                candidates,
                score,
                allowed,
                image_count=image_count,
                rank_tie_break=RANK_TIE_BREAK,
                cost_scale=COST_SCALE,
                exit_cost=EXIT_COST,
            )
        points, reuse_weight, result = knee_search(flow, tradeoff, fingerprint=fingerprint)
    else:
        points, result = [], flow.solve(reuse_weight)
    stayed = np.flatnonzero(result.ranks >= 0)
    ranks = result.ranks[stayed]
    images = result.image_rows[stayed]
    pairs = Pairs(
        stayed.astype(np.int32),
        images,
        ranks.astype(np.int16),
        score.astype(np.float32)[stayed, ranks],
        (images >= pool_images).astype(np.int8),
    )
    return pairs, float(reuse_weight), points


def own_and_other_pairs(
    candidates: np.ndarray,
    score: np.ndarray,
    own: np.ndarray,
    kept_pairs: Pairs,
    drawn_for: np.ndarray,
    pool_images: int,
    *,
    cut_score: float,
    reuse_weight: float,
    other_pictures: int,
) -> Pairs:
    """The own and the other pairs of the kept captions, a caption's pairs together, own first.
    ``kept_pairs`` are the kept first-flow pairs (their captions ascend); ``candidates``,
    ``score`` and ``own`` cover all captions; ``other_pictures`` is the number of flows of the
    other pictures."""
    kept_rows = kept_pairs.caption_row.astype(np.int64)
    sub_candidates = candidates[kept_rows]
    sub_score = score[kept_rows].astype(np.float64)
    sub_own = own[kept_rows]
    owner = np.asarray(drawn_for, dtype=np.int64)[np.maximum(sub_candidates, 0)]
    is_source = (owner == kept_rows[:, None]) & (sub_candidates >= 0)  # drawn for this row
    is_first = np.zeros(sub_candidates.shape, dtype=bool)  # the first-flow pick of each row
    is_first[np.arange(len(kept_rows)), kept_pairs.rank.astype(np.int64)] = True
    own_rows, own_ranks = own_pairs(
        sub_candidates, sub_score, sub_own, cut_score, is_source, is_first
    )
    # A kept caption takes the later passes of the other pictures only with an own pair (the pairs
    # emitted above, not a recount of the candidates: a text twin's picture may go to another
    # caption).
    first_pass_only = np.ones(len(kept_rows), dtype=bool)
    first_pass_only[own_rows] = False
    other_rows, other_ranks = other_pairs(
        sub_candidates,
        sub_score,
        sub_own,
        cut_score,
        reuse_weight,
        len(drawn_for),
        first_pass_only,
        other_pictures,
    )
    index = np.concatenate([own_rows, other_rows])
    rank = np.concatenate([own_ranks, other_ranks])
    role = np.concatenate([np.full(len(own_rows), ROLE_OWN), np.full(len(other_rows), ROLE_OTHER)])
    order = np.argsort(index, kind="stable")  # kept_rows ascend; own pairs come first in a caption
    index, rank, role = index[order], rank[order], role[order]
    images = sub_candidates[index, rank]
    return Pairs(
        kept_rows[index].astype(np.int32),
        images,
        rank.astype(np.int16),
        score[kept_rows[index], rank].astype(np.float32),
        (images >= pool_images).astype(np.int8),
        role.astype(np.int8),
    )


def build_pairs(
    candidates: np.ndarray,
    score: np.ndarray,
    own: np.ndarray,
    drawn_for: np.ndarray,
    pool_images: int,
    *,
    construction: Construction,
    min_score: float,
    keep_count: int,
    other_pictures: int = NUM_OTHER_PICTURES,
    tradeoff: Path | None = None,
) -> PairingResult:
    """The pairs of one arm over the union candidate graph.

    ``own`` ``[captions, K]`` bool (``passes.own_mask``) and ``drawn_for[image]`` (the caption row
    a picture was drawn for) say whose picture a candidate is; images below ``pool_images`` are SD
    pictures (origin 0). ``min_score`` is the exit line (SynC's lowest kept score) and
    ``keep_count`` the number of pairs to keep (SynC's count). ``other_pictures`` is the number of
    pictures of other captions a kept caption gets at most (one flow each; the method's count
    unless the recipe asks for fewer). The ``argmax`` construction has no flow: its
    ``reuse_weight`` is ``None``, ``min_score`` is recorded but no caption exits, the cut can fall
    below it and it has no other pictures.

    Deterministic: the same inputs give the same pairs, byte for byte once saved."""
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"Unknown pair construction {construction!r}; choose from {CONSTRUCTIONS}")
    candidates = np.asarray(candidates, dtype=np.int64)
    score = np.asarray(score, dtype=np.float32)  # one dtype for scores, min_score and cut_score
    require(
        np.shape(own) == candidates.shape,
        "own must hold one flag per candidate of the graph",
        repair="Compute it with passes.own_mask over the candidate graph",
    )
    image_count = len(drawn_for)
    # 1. first pass
    if construction in FLOW_CONSTRUCTIONS:
        first_pairs, reuse_weight, points = first_flow(
            candidates,
            score,
            pool_images,
            image_count,
            min_score=min_score,
            reuse_weight=NO_REUSE_WEIGHT if construction == MULTI_IMAGE_NO_REUSE else None,
            tradeoff=tradeoff,
        )
    else:  # SynC's rule on the union pool: no flow, hence no reuse weight
        first_pairs, reuse_weight, points = argmax_pairs(candidates, score, pool_images), None, []
    # 2. retention
    kept_positions, cut_score = keep_best(first_pairs.score, keep_count)
    kept_pairs = first_pairs.subset(kept_positions)
    # 3. own and 4. other pictures
    if construction in FLOW_CONSTRUCTIONS:
        require(
            cut_score >= min_score,
            "The cut lies below the minimum score of the first flow",
            repair="Check the minimum score and the pair count of the recipe",
        )
        pairs = own_and_other_pairs(
            candidates,
            score,
            np.asarray(own, dtype=bool),
            kept_pairs,
            drawn_for,
            pool_images,
            cut_score=cut_score,
            reuse_weight=reuse_weight,
            other_pictures=other_pictures,
        )
    else:
        pairs = kept_pairs
    require(
        len(pairs) > 0,
        "The construction gave no pair at all",
        repair="Check the minimum score, the cut and the construction of the recipe",
    )
    # 5. one picture per caption: every pair becomes the best pair of its caption
    collapsed_from = None
    if construction == ONE_IMAGE:
        collapsed_from, pairs = pairs, one_image_pairs(pairs)
    # 6. result
    summary = summarize(
        pairs,
        first_pairs=first_pairs,
        kept_pairs=kept_pairs,
        num_captions=len(candidates),
        image_count=image_count,
        construction=construction,
        min_score=min_score,
        cut_score=cut_score,
        keep_count=keep_count,
        reuse_weight=reuse_weight,
        weights_solved=[point.weight for point in points],
    )
    return PairingResult(
        pairs=pairs,
        first_pairs=first_pairs,
        kept_pairs=kept_pairs,
        kept_rows=kept_pairs.caption_row.astype(np.int64),
        construction=construction,
        reuse_weight=reuse_weight,
        min_score=min_score,
        cut_score=cut_score,
        keep_count=keep_count,
        other_pictures=other_pictures,
        collapsed_from=collapsed_from,
        points=points,
        summary=summary,
    )
