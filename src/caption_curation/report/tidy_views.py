"""How alike the images and the captions are that the main arm pairs with one caption
(``view_similarity``).

The similarity of two images is the cosine of their SigLIP2 image vectors, the ones stage 02 stored
for the pool pictures and stage 04 for the renders of the arm; the similarity of two captions is
the cosine of their sentence vectors (the ``sbert_text`` features of stage 02). A picture is *own*
to a caption when it was drawn from the caption (``role`` 1 of ``pairs.npz``) and *related* when it
was drawn from another one; it is a Stable Diffusion picture (``origin`` 0) or a render (1).

For every caption of the main arm with at least two paired images, every two of its images are one
image pair, in kinds: two own images (the pool picture and the render), an own and a related image
(also split by the generators of the two: both Stable Diffusion, both renders, or one of each), two
related images. The reference is every image of the arm's union pool against the image half the
pool away in storage order (row ``i`` against row ``(i + n // 2) mod n``). Two more image kinds
cover every re-rendered caption of the main arm (the caption's pool picture and its render) and,
where the study has the redraw arm, every caption it redraws (the pool picture and the redraw).
The caption kinds cover every pair with a related image (the caption and the caption the image was
drawn from) and ``RANDOM_PAIRS`` pairs of captions drawn at random with ``RANDOM_SEED``. The
vectors are read through memory maps in blocks of ``BLOCK_ROWS`` rows.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..data.feature_store import RowArray
from .errors import BadInputError
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN, REDRAW
from .study import Profile

BLOCK_ROWS = 10_000  # rows read at a time (10,000 x 768 float32 = 31 MB)
RANDOM_PAIRS = 100_000  # pairs of random captions
RANDOM_SEED = 4302
OWN_OWN, OWN_RELATED, RELATED_RELATED, UNRELATED = (
    "own_own",
    "own_related",
    "related_related",
    "unrelated",
)
OWN_RELATED_SD, OWN_RELATED_MIXED, OWN_RELATED_FLUX = (
    "own_related_sd",
    "own_related_mixed",
    "own_related_flux",
)
RENDERED_ORIGINAL, REDRAWN = "rendered_original", "redrawn"
CAPTION_RELATED, CAPTION_RANDOM = "caption_related", "caption_random"
KINDS = (
    OWN_OWN,
    OWN_RELATED,
    OWN_RELATED_SD,
    OWN_RELATED_MIXED,
    OWN_RELATED_FLUX,
    RELATED_RELATED,
    RENDERED_ORIGINAL,
    REDRAWN,
    UNRELATED,
    CAPTION_RELATED,
    CAPTION_RANDOM,
)
WITHIN = (
    OWN_OWN,
    OWN_RELATED,
    RELATED_RELATED,
    OWN_RELATED_SD,
    OWN_RELATED_MIXED,
    OWN_RELATED_FLUX,
)
OWN_RELATED_BY_GENERATORS = (OWN_RELATED_SD, OWN_RELATED_MIXED, OWN_RELATED_FLUX)  # 0, 1, 2 renders


def _unit(vectors: np.ndarray) -> np.ndarray:
    """The rows of ``vectors`` [n, d] scaled to length one."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Mean:
    """The running sum and count of similarities of one kind."""

    def __init__(self) -> None:
        self.total, self.count = 0.0, 0

    def add(self, similarity: np.ndarray) -> None:
        self.total += float(similarity.sum(dtype=np.float64))
        self.count += len(similarity)

    def mean(self) -> float | None:
        return self.total / self.count if self.count else None


def _within_captions(
    images: RowArray,
    caption: np.ndarray,
    image: np.ndarray,
    own: np.ndarray,
    render: np.ndarray,
) -> dict[str, Mean]:
    """The mean similarity of the images of one caption, by kind of image pair; ``own`` and
    ``render`` flag each pair's image as own and as a render. The pairs of a caption are next to
    each other (the layout of ``pairs.npz``)."""
    starts = np.flatnonzero(np.r_[True, caption[1:] != caption[:-1]])
    sizes = np.diff(np.r_[starts, len(caption)])
    if len(starts) != len(np.unique(caption)):
        raise BadInputError(
            "pairs.npz",
            "lists the pairs of a caption in more than one place",
            repair="Run stage 04 of the arm again",
        )
    means = {kind: Mean() for kind in WITHIN}
    for size in np.unique(sizes[sizes >= 2]):
        first = starts[sizes == size]
        step = max(1, BLOCK_ROWS // int(size))
        for begin in range(0, len(first), step):
            rows = first[begin : begin + step, None] + np.arange(size)  # [captions, size]
            vectors = _unit(images.take(image[rows.ravel()])).reshape(len(rows), size, -1)
            flags, renders = own[rows].astype(int), render[rows].astype(int)
            for a, b in itertools.combinations(range(size), 2):
                similarity = np.einsum("nd,nd->n", vectors[:, a], vectors[:, b])
                owned = flags[:, a] + flags[:, b]  # 0 related-related, 1 own-related, 2 own-own
                for count, kind in enumerate((RELATED_RELATED, OWN_RELATED, OWN_OWN)):
                    means[kind].add(similarity[owned == count])
                generators = renders[:, a] + renders[:, b]
                for count, kind in enumerate(OWN_RELATED_BY_GENERATORS):
                    means[kind].add(similarity[(owned == 1) & (generators == count)])
            images.release()
    return means


def mean_cosine(vectors: RowArray, first: np.ndarray, second: np.ndarray) -> Mean:
    """The cosine of the vector of every ``first[i]`` with that of ``second[i]``, in blocks."""
    mean = Mean()
    for begin in range(0, len(first), BLOCK_ROWS):
        block = slice(begin, begin + BLOCK_ROWS)
        mean.add(
            np.einsum(
                "nd,nd->n", _unit(vectors.take(first[block])), _unit(vectors.take(second[block]))
            )
        )
        vectors.release()
    return mean


def _unrelated(images: RowArray) -> Mean:
    """The similarity of every image of the pool to the image half the pool away."""
    total = len(images)
    rows = np.arange(total)
    return mean_cosine(images, rows, (rows + total // 2) % total)


def image_sources(renders: dict[str, np.ndarray], total: int) -> np.ndarray:
    """The caption every image of the union pool was drawn from: a pool picture from its own row,
    a render from the caption the render listing names."""
    source = np.arange(total, dtype=np.int64)
    source[renders["image_row"]] = renders["caption_row"]
    return source


def _row(profile: str, arm: str, kind: str, mean: Mean) -> Row:
    return {
        "profile": profile,
        "arm": arm,
        "kind": kind,
        "image_pairs": mean.count,
        "mean_similarity": mean.mean(),
    }


def _union(ctx: BuildContext, profile: Profile, arm: str) -> tuple[RowArray, int]:
    """The SigLIP2 image vectors of the pool and then of the renders of ``arm``, and the size of
    the pool."""
    pool = ctx.records.feature_store(profile, "pool_features")["siglip_image"]
    generated = ctx.records.feature_store(profile, "arm_features", arm=arm)["siglip_image"]
    return RowArray.concat([pool, generated]), len(pool)


def _redrawn(ctx: BuildContext, profile: Profile) -> Mean:
    """The similarity of the pool picture of every caption the redraw arm redraws and its redraw."""
    images, _ = _union(ctx, profile, REDRAW)
    renders = ctx.records.get(profile, "pairing_renders", arm=REDRAW)
    return mean_cosine(
        images, renders["caption_row"].astype(np.int64), renders["image_row"].astype(np.int64)
    )


def view_similarity(ctx: BuildContext) -> Built:
    """The mean similarity of the main arm's images and captions by kind, for every source."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        pairs = ctx.records.get(profile, "pairing_pairs", arm=MAIN)
        renders = ctx.records.get(profile, "pairing_renders", arm=MAIN)
        images, pool = _union(ctx, profile, MAIN)
        caption, image = pairs["caption_row"].astype(np.int64), pairs["image_row"].astype(np.int64)
        if image.max() >= len(images):
            raise BadInputError(
                "pairs.npz",
                f"names the image row {int(image.max())}, the arm's pool has {len(images)} rows",
                repair="Run stage 04 of the arm again",
            )
        role, origin = pairs["role"], pairs["origin"]
        means = _within_captions(images, caption, image, role == 1, origin == 1)
        means[UNRELATED] = _unrelated(images)
        rendered = renders["caption_row"].astype(np.int64)
        means[RENDERED_ORIGINAL] = mean_cosine(
            images, rendered, renders["image_row"].astype(np.int64)
        )
        text = ctx.records.feature_store(profile, "pool_features")["sbert_text"]
        related = role == 2
        source = image_sources(renders, len(images))
        means[CAPTION_RELATED] = mean_cosine(text, caption[related], source[image[related]])
        draw = np.random.default_rng(RANDOM_SEED).integers(0, pool, size=(2, RANDOM_PAIRS))
        means[CAPTION_RANDOM] = mean_cosine(text, draw[0], draw[1])
        rows += [_row(profile.source, MAIN, kind, means[kind]) for kind in KINDS if kind in means]
        if REDRAW in profile.arms():
            rows.append(_row(profile.source, REDRAW, REDRAWN, _redrawn(ctx, profile)))
    return Built({"view_similarity": rows})
