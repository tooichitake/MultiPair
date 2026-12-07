"""Random union candidate graphs for the own-plus pairing: SD pictures of every caption, renders of
a subset, captions that share their text, own pictures and twins' pictures mixed into the
candidates, coarse scores with many exact ties (as the fp16 round trip gives)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from caption_curation.pairing.construction import NUM_OTHER_PICTURES
from caption_curation.pairing.multi_image import build_pairs
from caption_curation.pairing.passes import own_mask
from caption_curation.pairing.result import PairingResult


@dataclass(frozen=True)
class MultiImageGraph:
    candidates: np.ndarray  # [captions, width] union image rows, distinct within a caption
    score: np.ndarray  # [captions, width] float32 round-trip scores
    drawn_for: np.ndarray  # [images] caption row a picture was drawn for
    caption_group: np.ndarray  # [captions] exact-text group
    pool_images: int  # SD pictures: image row r is the SD picture of caption r
    reference_scores: np.ndarray  # the best scores of the best 80 % captions (a SynC stand-in)

    @property
    def captions(self) -> int:
        return len(self.candidates)

    @property
    def image_count(self) -> int:
        return len(self.drawn_for)

    @property
    def min_score(self) -> float:
        return float(self.reference_scores.min())

    @property
    def keep_count(self) -> int:
        return len(self.reference_scores)


def multi_image_graph(
    captions: int = 80, width: int = 6, renders: int = 20, twin_groups: int = 6, seed: int = 0
) -> MultiImageGraph:
    rng = np.random.default_rng(seed)
    render_captions = np.sort(rng.choice(captions, size=renders, replace=False))
    render_of = np.full(captions, -1, dtype=np.int64)
    render_of[render_captions] = captions + np.arange(renders)
    drawn_for = np.concatenate([np.arange(captions), render_captions]).astype(np.int64)
    images = len(drawn_for)

    group = np.arange(captions)
    free = list(rng.permutation(captions))
    for _ in range(twin_groups):  # two or three captions with exactly the same text
        members = [free.pop() for _ in range(int(rng.integers(2, 4)))]
        group[members] = group[members[0]]

    candidates = np.empty((captions, width), dtype=np.int64)
    own_like = np.zeros((captions, width), dtype=bool)
    for row in range(captions):
        twins = np.flatnonzero(group == group[row])
        drawn = [(twin, True) for twin in twins]  # the SD picture of each caption with this text
        drawn += [(twin, False) for twin in twins if render_of[twin] >= 0]
        chosen = [int(twin if sd else render_of[twin]) for twin, sd in drawn if rng.random() < 0.7]
        chosen = list(map(int, rng.permutation(chosen)[: width - 1]))
        while len(chosen) < width:
            image = int(rng.integers(images))
            if image not in chosen:
                chosen.append(image)
        order = rng.permutation(width)
        candidates[row] = np.asarray(chosen)[order]
        own_like[row] = (drawn_for[candidates[row]] >= 0) & (
            group[drawn_for[candidates[row]]] == group[row]
        )
    # coarse scores (ties are common); the pictures drawn from the caption's text score a bit higher
    score = np.round(rng.uniform(0.55, 0.97, size=candidates.shape), 2)
    score = np.minimum(score + 0.03 * own_like, 1.0).astype(np.float16).astype(np.float32)
    best = np.sort(score.max(axis=1))[::-1]
    return MultiImageGraph(
        candidates, score, drawn_for, group, captions, best[: int(0.8 * captions)].copy()
    )


def own_of(graph: MultiImageGraph, candidates: np.ndarray | None = None) -> np.ndarray:
    """``[captions, K]`` bool: the candidates drawn from the caption's own text."""
    candidates = graph.candidates if candidates is None else candidates
    return own_mask(candidates, graph.drawn_for, graph.caption_group)


def invariant_arguments(
    graph: MultiImageGraph,
    result: PairingResult,
    *,
    candidates: np.ndarray | None = None,
    score: np.ndarray | None = None,
) -> dict:
    """The keyword arguments of ``pair_invariants`` for ``result`` built on the graph (or on the
    given candidates and scores)."""
    candidates = graph.candidates if candidates is None else candidates
    return {
        "candidates": candidates,
        "score": graph.score if score is None else score,
        "own": own_of(graph, candidates),
        "min_score": result.min_score,
        "cut_score": result.cut_score,
        "kept_rows": result.kept_rows,
        "construction": result.construction,
        "image_count": graph.image_count,
        "first_pairs": result.first_pairs,
        "pool_images": graph.pool_images,
        "other_pictures": result.other_pictures,
        "collapsed_from": result.collapsed_from,
    }


def build(
    graph: MultiImageGraph,
    construction: str = "multi_image",
    *,
    candidates: np.ndarray | None = None,
    score: np.ndarray | None = None,
    min_score: float | None = None,
    keep_count: int | None = None,
    other_pictures: int = NUM_OTHER_PICTURES,
    tradeoff: Path | None = None,
) -> PairingResult:
    """``build_pairs`` on the graph with the limits of its SynC stand-in unless given."""
    candidates = graph.candidates if candidates is None else candidates
    return build_pairs(
        candidates,
        graph.score if score is None else score,
        own_of(graph, candidates),
        graph.drawn_for,
        graph.pool_images,
        construction=construction,
        min_score=graph.min_score if min_score is None else min_score,
        keep_count=graph.keep_count if keep_count is None else keep_count,
        other_pictures=other_pictures,
        tradeoff=tradeoff,
    )
