"""The round-trip score of a pair, also for pairs without one."""

from __future__ import annotations

import numpy as np

from caption_curation.assignment import pair_scores
from caption_curation.data.pairs import Pairs


def test_pairing_scores_cover_pairs_without_a_round_trip_score():
    pairs = Pairs(
        np.array([0, 1, 3], dtype=np.int32),
        np.array([5, 6, 7], dtype=np.int64),
        np.array([0, 2, -1], dtype=np.int16),
        np.array([0.9, 0.7, np.nan], dtype=np.float32),
        np.zeros(3, dtype=np.int8),
    )
    best = np.array([0.9, 0.9, 0.9, 0.9], dtype=np.float32)
    scores = pair_scores.pairing_scores(pairs, best)
    assert scores["pairs"] == 3 and scores["scored_pairs"] == 2
    assert np.isclose(scores["mean_score"], 0.8)
    assert np.isclose(scores["mean_loss_vs_own_best"], 0.1)
    assert scores["share_not_on_best"] == 0.5
