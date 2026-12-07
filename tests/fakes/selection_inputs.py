"""Synthetic stage-02 products for the selector tests (a few hundred captions, milliseconds).

The arrays follow the layout of the real ones: ``forward_indices`` are the first 15 entries of the
Top-50 lists, the Top-50 similarities fall from left to right, some captions retrieve their own SD
picture (picture row = caption row), the SD-only flow picks one picture per caption.
"""

from __future__ import annotations

import numpy as np

from caption_curation.config import SelectionConfig
from caption_curation.selection.features import FeatureInputs

WORDS = np.array(
    [
        *("a", "man", "two", "red", "dogs", "running", "on", "the", "grass", "near", "a", "white"),
        *(
            "car",
            "and",
            "several",
            "people",
            "standing",
            "with",
            "umbrellas",
            "under",
            "3",
            "trees",
        ),
        *("playing", "in", "snow", "beside", "the", "old", "blue", "bus"),
    ]
)


MIN_SCORE = 0.75  # the round-trip score that counts as served in the synthetic source


def small_config(**changes) -> SelectionConfig:
    """A configuration small enough for synthetic data (the structure is the real one)."""
    fields = {
        "num_clusters": 4,
        "num_components": 3,
        "typicality_sample": 120,
        "kmeans_max_iter": 10,
        "kmeans_batch_size": 64,
        "chunk_rows": 100,
        "pilot_size": 20,
    }
    return SelectionConfig(**{**fields, **changes})


def make_inputs(size: int = 240, seed: int = 0) -> FeatureInputs:
    rng = np.random.default_rng(seed)
    texts = [
        " ".join(rng.choice(WORDS, rng.integers(3, 12)))
        + (", " + " ".join(rng.choice(WORDS, 3)) if rng.random() < 0.3 else "")
        for _ in range(size)
    ]
    texts[7] = texts[3]  # an exact duplicate caption
    rows = np.arange(size)
    candidates = np.stack([rng.permutation(size)[:50] for _ in range(size)])
    own = rng.random(size) < 0.5
    candidates[own, rng.integers(0, 50, own.sum())] = rows[own]
    similarity = -np.sort(-rng.random((size, 50)), axis=1).astype(np.float32)
    # the round trip of fp16 scores, a few perfect ones, the Top-15 are the first 15 candidates
    edge = rng.random((size, 15)).astype(np.float16).astype(np.float32)
    edge[rng.random((size, 15)) < 0.05] = 1.0
    flow_image = candidates[:, 0].astype(np.int64)
    return FeatureInputs(
        texts=texts,
        edge_scores=edge,
        forward_indices=candidates[:, :15].astype(np.int64),
        top50_indices=candidates.astype(np.int64),
        top50_similarities=similarity,
        reverse_top2=rng.integers(0, size, (size, 2)),
        flow_image_row=flow_image,
        flow_rank=np.zeros(size, np.int16),
        flow_score=edge[:, 0].copy(),
        embeddings={
            "sbert": rng.normal(size=(size, 12)).astype(np.float32),
            "sigtext": rng.normal(size=(size, 10)).astype(np.float32),
            "sigimg": rng.normal(size=(size, 10)).astype(np.float32),
        },
        min_score=MIN_SCORE,
    )
