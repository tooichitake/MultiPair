"""How the arms use the re-rendered images and which captions they keep: the retention of the
poorly matched captions, the captions with an own image, the re-rendered images that are paired
with their own caption and the length of the retained captions.

An image is *own* to a caption when it was drawn from it or from a caption with the same text (its
pool picture or its render; the method's rule, which matters where captions repeat); every other
picture a caption is paired with is a related image. The poorly matched group is the second
group of the main arm's priority rule (the captions after the pilot in its render order). A
number is a share or a mean over a base of captions or images, named by ``measure`` and ``group``.
The measure ``sync_image_kept`` is the share of the captions that both SynC and the arm retain
and that the arm pairs with at least two images whose SynC picture is one of those images.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..registry import method_spec
from .errors import BadInputError
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN, SYNC
from .study import Profile

POOR = "poorly_matched"
RENDERED = "rendered_kept"  # retained captions that the arm re-rendered
RENDERS = "renders"  # the re-rendered images of the arm
KEPT = "kept"  # the retained captions
OWN, NOT_OWN = "own_image", "no_own_image"
SYNC_KEPT, MULTI = "sync_image_kept", "two_or_more_images"


def _captions(ctx: BuildContext, profile: Profile) -> tuple[np.ndarray, np.ndarray]:
    """The words of every caption (``len(text.split())``) and the number of its text (captions
    with the same text share it), in the order of the stage-01 table."""
    numbers: dict[str, int] = {}
    words, texts = [], []
    for row in ctx.records.stream(profile, "captions"):
        words.append(len(row["text"].split()))
        texts.append(numbers.setdefault(row["text"], len(numbers)))
    return np.array(words, dtype=np.int64), np.array(texts, dtype=np.int64)


def _poor_rows(ctx: BuildContext, profile: Profile) -> np.ndarray:
    """The caption rows of the poorly matched group: the main arm's render order, after the pilot,
    as many as its priority record counts."""
    priority = ctx.records.get(profile, "pairing_summary", arm=MAIN)["pool"]["priority"]
    order = ctx.records.get(profile, "pairing_renders", arm=MAIN)["caption_row"]
    start = int(priority["pilot"])
    return order[start : start + int(priority["poor_match"])].astype(np.int64)


def _pairs(ctx: BuildContext, profile: Profile, arm: str) -> dict[str, np.ndarray]:
    if method_spec(arm).pairing is None:
        return ctx.records.get(profile, "baseline_pairs", method=arm)
    return ctx.records.get(profile, "pairing_pairs", arm=arm)


def _source_of_image(ctx: BuildContext, profile: Profile, arm: str, captions: int):
    """The caption each picture of the arm's pool was drawn from, and the arm's renders (empty
    for an arm without): rows below ``captions`` are pool pictures of their own caption."""
    recipe = method_spec(arm).pairing
    if recipe is None or not recipe.renders:
        return np.arange(captions, dtype=np.int64), np.empty(0, dtype=np.int64)
    renders = ctx.records.get(profile, "pairing_renders", arm=arm)
    rows = np.asarray(renders["image_row"], dtype=np.int64)
    source = np.arange(max(captions, int(rows.max()) + 1), dtype=np.int64)
    source[rows] = renders["caption_row"]
    return source, np.asarray(renders["caption_row"], dtype=np.int64)


def render_use(ctx: BuildContext) -> Built:
    """The rows of every arm of every source, see the module docstring."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        words, texts = _captions(ctx, profile)
        poor = _poor_rows(ctx, profile)
        for arm in profile.arms():
            rows += _arm_rows(ctx, profile, arm, words, texts, poor)
    return Built({"render_use": rows})


def _sync_image_row(
    row: Callable[[str, str, int, float | None], Row],
    sync: dict[str, np.ndarray],
    caption: np.ndarray,
    image: np.ndarray,
    captions: int,
) -> Row:
    """Among the captions SynC and the arm both retain and the arm pairs with two or more images,
    the share whose SynC image is one of the arm's images."""
    sync_image = np.full(captions, -1, dtype=np.int64)
    sync_image[np.asarray(sync["caption_row"], dtype=np.int64)] = sync["image_row"]
    hit = np.zeros(captions, dtype=bool)
    hit[caption[image == sync_image[caption]]] = True
    base = (np.bincount(caption, minlength=captions) >= 2) & (sync_image >= 0)
    return row(SYNC_KEPT, MULTI, int(base.sum()), float(hit[base].mean()) if base.any() else None)


def _arm_rows(
    ctx: BuildContext,
    profile: Profile,
    arm: str,
    words: np.ndarray,
    texts: np.ndarray,
    poor: np.ndarray,
) -> list[Row]:
    captions = len(words)
    columns = _pairs(ctx, profile, arm)
    caption = np.asarray(columns["caption_row"], dtype=np.int64)
    image = np.asarray(columns["image_row"], dtype=np.int64)
    source, rendered_rows = _source_of_image(ctx, profile, arm, captions)
    if len(image) and int(image.max()) >= len(source):
        raise BadInputError(
            f"{profile.source}/04_pairing/{arm}/pairs.npz",
            f"names the image row {int(image.max())} that the render listing does not hold",
            repair="Run stage 04 of the arm again",
        )
    kept = np.zeros(captions, dtype=bool)
    kept[caption] = True
    own = texts[source[image]] == texts[caption]  # drawn from the caption's text
    own_caption = np.zeros(captions, dtype=bool)
    own_caption[caption[own]] = True
    key = {"profile": profile.source, "arm": arm}

    def row(measure: str, group: str, count: int, value: float | None) -> Row:
        return key | {"measure": measure, "group": group, "captions": count, "value": value}

    out = [
        row("retained", POOR, len(poor), float(kept[poor].mean())),
        row("own_image", KEPT, int(kept.sum()), float(own_caption[kept].mean())),
        row("mean_words", OWN, int(own_caption.sum()), float(words[own_caption].mean())),
        row(
            "mean_words",
            NOT_OWN,
            int((kept & ~own_caption).sum()),
            float(words[kept & ~own_caption].mean()) if (kept & ~own_caption).any() else None,
        ),
    ]
    if method_spec(arm).pairing is not None:
        out.append(_sync_image_row(row, _pairs(ctx, profile, SYNC), caption, image, captions))
    if len(rendered_rows):
        rendered = np.zeros(captions, dtype=bool)
        rendered[rendered_rows] = True
        base = rendered & kept
        on_render = own & (image >= captions)
        on_pool = own & (image < captions)
        with_render, with_pool = np.zeros(captions, bool), np.zeros(captions, bool)
        with_render[caption[on_render]] = True
        with_pool[caption[on_pool]] = True
        out += [
            row("render_paired_own", RENDERED, int(base.sum()), float(with_render[base].mean())),
            row("original_paired_own", RENDERED, int(base.sum()), float(with_pool[base].mean())),
            row(
                "render_paired_own",
                RENDERS,
                len(rendered_rows),
                float(np.unique(image[on_render]).size / len(rendered_rows)),
            ),
        ]
    return out
