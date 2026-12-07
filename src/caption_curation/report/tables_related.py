"""The table of what the related images are: how close the captions and the images behind a
caption's related images are to the caption and to its own image, in each caption source.

Every number is the mean similarity of ``view_similarity`` of a kind, or the similarity of two
captions of one photograph (``same_photo``), two decimals; a kind a source does not have (the
redraw by Stable Diffusion v1.4 exists for COCO only, the photographs for the sources whose
captions were written for them) is ``--``.
"""

from __future__ import annotations

from .latex import MISSING, heading, row
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, MAIN, MAIN_CAPTIONER, PAPER_SOURCES, REDRAW
from .study import Need
from .table_kit import MIDRULE, number, pick, source_title, table_of, tabular, tight, written
from .tidy_photos import CAPTION_SIMILARITY, written_for_photographs
from .tidy_views import (
    CAPTION_RANDOM,
    CAPTION_RELATED,
    OWN_RELATED_MIXED,
    OWN_RELATED_SD,
    REDRAWN,
    RENDERED_ORIGINAL,
    UNRELATED,
)

# (kind, label) of the rows by block: the similarity of the captions and of the images.
CAPTION_ROWS = (
    (CAPTION_RELATED, "Caption and its related caption"),
    (CAPTION_SIMILARITY, "Two captions of one photograph"),
    (CAPTION_RANDOM, "Two random captions"),
)
IMAGE_ROWS = (
    (OWN_RELATED_SD, "Own and related, both SD"),
    (REDRAWN, "Original and SD v1.4 re-rendering"),
    (OWN_RELATED_MIXED, "Own and related, SD and FLUX"),
    (RENDERED_ORIGINAL, "Original and re-rendered image"),
    (UNRELATED, "Two random images of the pool"),
)


def tab_related(ctx: BuildContext) -> Built:
    """The caption and image similarity of the main arm's pairs in the four caption sources."""
    name = "tab_related"
    views = table_of(ctx, "view_similarity")
    photos = table_of(ctx, "same_photo")
    sources = list(PAPER_SOURCES)
    lines = [" & ".join(["", *map(source_title, sources)]) + r" \\", MIDRULE]
    for block, rows in (("Caption similarity", CAPTION_ROWS), ("Image similarity", IMAGE_ROWS)):
        lines.append(heading(1 + len(sources), block))
        for kind, label in rows:
            cells = []
            for source in sources:
                if kind == CAPTION_SIMILARITY:
                    if not written_for_photographs(source):
                        cells.append(MISSING)  # one caption per image: no two of one photograph
                        continue
                    found = pick(
                        name, photos, label, source_title(source), profile=source, measure=kind
                    )
                    cells.append(_similarity(found["value"]))
                    continue
                present = [r for r in views if r["profile"] == source and r["kind"] == kind]
                if not present and kind == REDRAWN:
                    cells.append(MISSING)  # only the COCO study redraws the images
                    continue
                found = pick(name, views, label, source_title(source), profile=source, kind=kind)
                cells.append(_similarity(found["mean_similarity"]))
            lines.append(row([label, *cells]))
        if block == "Caption similarity":
            lines.append(MIDRULE)
    return written(name, tabular(tight("l" + "c" * len(sources)), lines))


def _similarity(value: float | None) -> str:
    return MISSING if value is None else number(value, 2)


OUTPUTS = (
    Output(
        "tab_related",
        ("tables/tab_related.tex",),
        (
            *(Need(source, MAIN_CAPTIONER, (MAIN,)) for source in PAPER_SOURCES),
            Need(COCO, MAIN_CAPTIONER, (REDRAW,)),
        ),
        (),
        tab_related,
    ),
)
