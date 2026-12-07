"""A crowded candidate graph and the stage-02 flow over it, for the tests of the assignment."""

from __future__ import annotations

import numpy as np

from caption_curation.assignment.masked_flow import MaskedFlow


def crowded(n: int = 40, m: int = 30, k: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Candidates that favour a few popular images, with many exact score ties (as in SynC)."""
    rng = np.random.default_rng(seed)
    popularity = rng.dirichlet(np.full(m, 0.3))
    candidates = np.stack([rng.choice(m, size=k, replace=False, p=popularity) for _ in range(n)])
    scores = np.round(rng.uniform(0.6, 1.0, size=(n, k)), 1)  # coarse: ties are common
    scores[:, 0] = 1.0
    return candidates, scores


def plain_flow(
    candidates: np.ndarray,
    scores: np.ndarray,
    image_count: int,
    *,
    rank_tie_break: float = 1e-8,
    cost_scale: int = 10**9,
) -> MaskedFlow:
    """The registered flow of stage 02: every candidate allowed, no exit."""
    return MaskedFlow(
        candidates,
        scores,
        np.asarray(candidates) >= 0,
        image_count,
        rank_tie_break=rank_tie_break,
        cost_scale=cost_scale,
        exit_cost=None,
    )
