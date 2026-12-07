"""Scores of an assignment against each caption's best candidate: the per-method summary of the
pairs and the tie analysis of the best candidates. Pure functions of arrays."""

from __future__ import annotations

import numpy as np

from ..data.pairs import Pairs
from .knee import KNEE_X, assignment_statistics


def pairing_scores(pairs: Pairs, best: np.ndarray) -> dict:
    """Round-trip score of a method's pairs against each kept caption's own best candidate, with
    the same fields for every method (``flow`` also carries them at the top level over every
    caption). ``scored_pairs`` counts pairs whose image is a candidate of its
    caption (``pcmnet`` keeps pairs outside the Top-15, which have no round-trip score)."""
    score = pairs.score.astype(np.float64)
    known = np.isfinite(score)
    loss = best[pairs.caption_row][known].astype(np.float64) - score[known]
    return {
        "pairs": len(pairs),
        "scored_pairs": int(known.sum()),
        "mean_score": float(score[known].mean()) if known.any() else None,
        KNEE_X: float(loss.mean()) if known.any() else None,
        "share_not_on_best": float((loss > 0).mean()) if known.any() else None,
    }


def tie_analysis(
    scores: np.ndarray,
    candidates: np.ndarray,
    best: np.ndarray,
    image_count: int,
    seed: int,
    first_candidate: dict,
) -> dict:
    """How many captions have tied best candidates, and the image use under random tie-breaking
    next to the first-candidate argmax (SynC's, the flow at ``w = 0``) over every caption.

    ``best`` is every caption's best score (``scores.max(axis=1)``, same dtype as ``scores``).
    """
    on_best = scores == best[:, None]
    tied = on_best.sum(axis=1)
    rng = np.random.default_rng(seed)
    noise = rng.random(scores.shape) * on_best
    ranks = np.argmax(noise, axis=1)
    rows = candidates[np.arange(len(scores)), ranks]
    statistics = assignment_statistics(
        rows,
        scores[np.arange(len(scores)), ranks].astype(np.float64),
        best.astype(np.float64),
        image_count,
    )
    return {
        "captions_with_tied_best": int((tied > 1).sum()),
        "share_with_tied_best": float((tied > 1).mean()),
        "tie_size_histogram": np.bincount(tied).tolist(),
        "first_candidate_argmax": first_candidate,
        "random_tie_break": statistics,
        "seed": seed,
    }
