"""Captions of one photograph (``same_photo``): how often a related image of the main arm was drawn
from a caption of the same photograph, and how alike two captions of one photograph are.

The captions of COCO and Flickr30k were written for photographs, five to a photograph, in the
Karpathy release that stage 01 read (its ``metadata.json`` names the file and its SHA-256). A
caption of the source is matched to the photographs of the release's training splits
(``KARPATHY_SPLITS``) whose sentences have its text (lower case, the final period dropped, runs of
white space as one space); a text several photographs share matches all of them, and two captions
share a photograph when their sets meet. A caption without a match is left out of every base. The
sources whose captions were not written for photographs (CC3M, SS1M) have no row.

Measures, by profile:

- ``matched``: the share of the source's captions that match a photograph (base: captions).
- ``related_same_photo``: among ``SAMPLE_PAIRS`` related pairs of the main arm (``role`` 2 of its
  ``pairs.npz``) drawn without replacement by ``numpy.random.default_rng(SAMPLE_SEED)`` (all of
  them when there are fewer), the share whose caption and the caption the image was drawn from
  share a photograph, over the pairs whose two captions both match (base: those pairs).
- ``caption_similarity``: the mean cosine of the sentence vectors (``sbert_text`` of stage 02) of
  the first two captions, in caption order, of every photograph that two or more captions match
  alone (a caption matching one photograph), for the first ``PHOTOS`` such photographs in the order
  of their first caption (base: photographs).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..benchmarks import benchmark_spec
from ..utils.io import read_json
from .errors import BadInputError
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN
from .study import Profile
from .tidy_views import image_sources, mean_cosine

KARPATHY_SPLITS = ("train", "restval")  # the splits whose photographs the training captions name
SAMPLE_PAIRS = 300_000  # related pairs measured
SAMPLE_SEED = 20261129
PHOTOS = 100_000  # photographs whose first two captions are compared
MATCHED, RELATED_SAME_PHOTO, CAPTION_SIMILARITY = (
    "matched",
    "related_same_photo",
    "caption_similarity",
)
RELATED_PAIR = 2  # the ``role`` of a related image in ``pairs.npz``

Photos = list[frozenset[int] | None]  # per caption row: the photographs its text matches


def normal_text(text: str) -> str:
    """A caption as it is matched: lower case, the final period dropped, white space as one."""
    return " ".join(text.lower().strip().rstrip(".").split())


def written_for_photographs(source: str) -> bool:
    """Whether a source's captions come from a Karpathy release: its own benchmark of the same
    name is read from one."""
    try:
        return benchmark_spec(source).loader == "karpathy"
    except ValueError:
        return False


def _photographs(path) -> dict[str, frozenset[int]]:
    """The photographs of the training splits of a Karpathy release by the normal text of their
    sentences (``cocoid`` for COCO, ``imgid`` for Flickr30k)."""
    found: dict[str, set[int]] = {}
    for image in read_json(path)["images"]:
        if image["split"] in KARPATHY_SPLITS:
            photo = int(image.get("cocoid", image["imgid"]))
            for sentence in image["sentences"]:
                found.setdefault(normal_text(sentence["raw"]), set()).add(photo)
    return {text: frozenset(photos) for text, photos in found.items()}


def _caption_photos(ctx: BuildContext, profile: Profile) -> Photos:
    """The photographs each caption of the stage-01 table matches (``None`` without a match)."""
    spec = benchmark_spec(profile.source)
    by_text = _photographs(ctx.records.annotation(profile, spec.name, spec.split))
    return [
        by_text.get(normal_text(row["text"])) for row in ctx.records.stream(profile, "captions")
    ]


def _related_pairs(ctx: BuildContext, profile: Profile, captions: int) -> np.ndarray:
    """A sample of the main arm's related pairs: (caption, caption the image was drawn from),
    [pairs, 2], in the order drawn."""
    pairs = ctx.records.get(profile, "pairing_pairs", arm=MAIN)
    renders = ctx.records.get(profile, "pairing_renders", arm=MAIN)
    image = pairs["image_row"].astype(np.int64)
    total = captions + len(renders["image_row"])
    if len(image) and int(image.max()) >= total:
        raise BadInputError(
            f"{profile.source}/04_pairing/{MAIN}/pairs.npz",
            f"names the image row {int(image.max())}, the arm's pool has {total} rows",
            repair="Run stage 04 of the arm again",
        )
    related = np.flatnonzero(pairs["role"] == RELATED_PAIR)
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = rng.choice(related, min(SAMPLE_PAIRS, len(related)), replace=False)
    source = image_sources(renders, total)
    return np.stack([pairs["caption_row"][chosen].astype(np.int64), source[image[chosen]]], axis=1)


def _same_photo_share(photos: Photos, pairs: Iterable[tuple[int, int]]) -> tuple[int, float | None]:
    """Over the pairs whose two captions match a photograph: their number and the share that
    share one."""
    both = same = 0
    for first, second in pairs:
        a, b = photos[first], photos[second]
        if a is not None and b is not None:
            both += 1
            same += bool(a & b)
    return both, (same / both if both else None)


def _first_two(photos: Photos) -> np.ndarray:
    """The first two caption rows of every photograph two or more captions match alone, for the
    first ``PHOTOS`` photographs in the order of their first caption, [photographs, 2]."""
    rows: dict[int, list[int]] = {}
    for row, matched in enumerate(photos):
        if matched is not None and len(matched) == 1:
            rows.setdefault(next(iter(matched)), []).append(row)
    firsts = [found[:2] for found in rows.values() if len(found) >= 2][:PHOTOS]
    return np.array(firsts, dtype=np.int64).reshape(-1, 2)


def same_photo(ctx: BuildContext) -> Built:
    """The rows of every source whose captions were written for photographs."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        if not written_for_photographs(profile.source):
            continue
        photos = _caption_photos(ctx, profile)
        matched = sum(found is not None for found in photos)
        pairs, share = _same_photo_share(photos, _related_pairs(ctx, profile, len(photos)).tolist())
        firsts = _first_two(photos)
        text = ctx.records.feature_store(profile, "pool_features")["sbert_text"]
        similarity = mean_cosine(text, firsts[:, 0], firsts[:, 1])
        rows += [
            _row(profile, MATCHED, len(photos), matched / len(photos) if photos else None),
            _row(profile, RELATED_SAME_PHOTO, pairs, share),
            _row(profile, CAPTION_SIMILARITY, similarity.count, similarity.mean()),
        ]
    return Built({"same_photo": rows})


def _row(profile: Profile, measure: str, base: int, value: float | None) -> Row:
    return {"profile": profile.source, "measure": measure, "base": base, "value": value}
