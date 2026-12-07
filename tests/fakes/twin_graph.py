"""Union candidate graphs whose captions come in large groups of exactly the same text.

Captions with the same text have the same SigLIP2 vector, so the retrieval gives them the same
Top-K list and the same round-trip scores: the rows of a group are identical. The list holds the
SD picture of every member and the render of every member that has one (the pictures drawn from
that text), then other pictures. A group of g members therefore lists up to 2g own pictures, and
without a cap every member would take all of them (CC3M: 12.8 % of the captions share their text).
"""

from __future__ import annotations

import numpy as np

from fakes.multi_image_graph import MultiImageGraph


def twin_graph(
    captions: int = 70,
    width: int = 15,
    renders: int = 25,
    group_sizes: tuple[int, ...] = (8, 5, 3, 2, 2),
    seed: int = 0,
) -> MultiImageGraph:
    rng = np.random.default_rng(seed)
    render_captions = np.sort(rng.choice(captions, size=renders, replace=False))
    render_of = np.full(captions, -1, dtype=np.int64)
    render_of[render_captions] = captions + np.arange(renders)
    drawn_for = np.concatenate([np.arange(captions), render_captions]).astype(np.int64)
    images = len(drawn_for)

    group = np.arange(captions)
    free = list(rng.permutation(captions))
    for size in group_sizes:
        members = [free.pop() for _ in range(size)]
        group[members] = group[members[0]]

    candidates = np.empty((captions, width), dtype=np.int64)
    score = np.empty((captions, width), dtype=np.float32)
    done: dict[int, int] = {}  # group id -> first row built (the others copy it)
    for row in range(captions):
        if group[row] in done:
            candidates[row], score[row] = candidates[done[group[row]]], score[done[group[row]]]
            continue
        done[group[row]] = row
        twins = np.flatnonzero(group == group[row])
        own = [int(twin) for twin in twins] + [
            int(render_of[t]) for t in twins if render_of[t] >= 0
        ]
        chosen = list(map(int, rng.permutation(own)[:width]))
        while len(chosen) < width:
            image = int(rng.integers(images))
            if image not in chosen:
                chosen.append(image)
        order = rng.permutation(width)
        candidates[row] = np.asarray(chosen)[order]
        own_like = (drawn_for[candidates[row]] >= 0) & (
            group[drawn_for[candidates[row]]] == group[row]
        )
        values = np.round(rng.uniform(0.55, 0.97, size=width), 2) + 0.03 * own_like
        score[row] = np.minimum(values, 1.0).astype(np.float16).astype(np.float32)
    best = np.sort(score.max(axis=1))[::-1]
    return MultiImageGraph(
        candidates, score, drawn_for, group, captions, best[: int(0.8 * captions)].copy()
    )
