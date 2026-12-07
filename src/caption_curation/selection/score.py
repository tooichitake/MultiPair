"""The rank-sum score and the learned order of the captions.

    score = rank(-best SD round trip) + rank(predicted gain) + rank(-nearness to the nearest
            SigLIP2-text k-means centre)

Each ``rank`` is the average rank scaled to (0, 1], so a caption scores high when its SD pool is
poor (a low best round trip), a render is predicted to fit it much better than its SD picture,
and its text is atypical (far from every centre). A fixed 1e-9 jitter breaks ties. The captions
are ordered by descending score (the learned order).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from ..config import SelectionConfig
from ..utils.integrity import require
from .features import FeatureTable


def _unit_rank(values: np.ndarray) -> np.ndarray:
    """Average rank of every value (ties share their mean rank), scaled to (0, 1]."""
    return rankdata(values) / len(values)


def rank_sum_score(
    best_round_trip: np.ndarray,
    predicted_gain: np.ndarray,
    near_centroid: np.ndarray,
    *,
    tie_seed: int = 9,
    tie_scale: float = 1e-9,
) -> np.ndarray:
    """The score of every caption (float64, higher = rendered earlier); inputs are ``[N]``."""
    best_round_trip = np.asarray(best_round_trip, dtype=np.float64)
    predicted_gain = np.asarray(predicted_gain, dtype=np.float64)
    near_centroid = np.asarray(near_centroid, dtype=np.float64)
    require(
        len(best_round_trip) == len(predicted_gain) == len(near_centroid),
        "The three score terms have different lengths",
        repair="Compute them for the same captions",
    )
    for name, term in (
        ("best round trip", best_round_trip),
        ("predicted gain", predicted_gain),
        ("nearness to a centre", near_centroid),
    ):
        # a NaN would rank last and an inf tie with the rest: the order would be wrong silently
        require(
            bool(np.isfinite(term).all()),
            f"The {name} of {int((~np.isfinite(term)).sum())} captions is not finite",
            repair="Recompute the feature table and the gain model; do not select on a broken "
            "score",
        )
    score = _unit_rank(-best_round_trip) + _unit_rank(predicted_gain) + _unit_rank(-near_centroid)
    return score + np.random.default_rng(tie_seed).random(len(score)) * tie_scale


def score_table(
    table: FeatureTable, predicted_gain: np.ndarray, config: SelectionConfig
) -> np.ndarray:
    """The score of every caption from the feature table and the predicted gain."""
    return rank_sum_score(
        table.column("sd_best_rt"),
        predicted_gain,
        table.column("sigtext_near_centroid"),
        tie_seed=config.tie_seed,
        tie_scale=config.tie_scale,
    )


def ranking(score: np.ndarray) -> np.ndarray:
    """All caption rows by descending score (a permutation; stable on equal scores)."""
    require(
        bool(np.isfinite(score).all()),
        "A score is not finite, so the ranking would be arbitrary",
        repair="Compute the score with rank_sum_score from finite terms",
    )
    return np.argsort(-np.asarray(score), kind="stable").astype(np.int64)


def random_ranking(corpus_size: int, seed: int) -> np.ndarray:
    """All caption rows in a seeded uniform random order (the ``random`` selector's counterpart of
    ``ranking``: the captions of a share are its first ``num_renders``, nested across shares)."""
    return np.random.default_rng(seed).permutation(corpus_size).astype(np.int64)
