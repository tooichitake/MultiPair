"""The figures with pictures: the teaser and framework crops, the five example figures of the
paper and the training pairs of the four caption sources of the supplement, written as JPEG crops
and LaTeX fragments below ``figures/``.

Every figure of the COCO study reads ``examples.csv`` (the picks, ``examples``) and the picture
files it names; the supplement's figure draws its picks itself (``examples.source_pair_rows``) and
writes them as ``examples_sources.csv``. Each file is checked against the SHA-256 the table holds
and joins the manifest. The crops keep the
names the paper's LaTeX includes (``qual_test<k>.jpg``, ``qual_sel<k>.jpg``,
``qual_pair<k>_<kind>.jpg``, ``qual_multi<k>_<j>.jpg``, ``qual_spair<k>_<j>.jpg``,
``tz_<role>_<kind>.jpg``); the fragments (``fig_qual_captions.tex`` and its three siblings) lay
them out as minipages. The label
of an arm is its registry title.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from .examples import NEEDS, READS, build_examples, source_pair_rows
from .examples_rules import (
    CAPTIONS,
    RERENDERED,
    SELECTED,
    TEASER,
    TRAINING_PAIRS,
    TRAINING_PAIRS_SOURCES,
)
from .examples_table import PICTURE
from .figure_fragments import (
    captions_fragment,
    pairs_fragment,
    rerendered_fragment,
    sources_fragment,
)
from .outputs import BuildContext, Built, Output, Row
from .paper_layout import MAIN, MAIN_CAPTIONER, PAPER_SOURCES
from .pictures import crop, file_suffix, jpeg, read_image, source_width
from .study import Need
from .table_arms import title
from .table_kit import source_title

MIN_DPI = 320  # pixels per printed inch that every picture of a figure has at least
# The printed width in inches of a picture of each figure (the paper's layouts) and the width in
# pixels the crop is written at (at least ``MIN_DPI`` times the printed width).
PRINTED = {
    CAPTIONS: 1.66,
    SELECTED: 1.66,
    RERENDERED: 0.87,
    TRAINING_PAIRS: 0.83,  # the widest slot of the pairs figure (0.66 in in a row of five)
    TRAINING_PAIRS_SOURCES: 0.48,  # a slot of the supplement's pairs figure
    TEASER: 0.75,
}
WIDTH = {
    CAPTIONS: 540,
    SELECTED: 540,
    RERENDERED: 288,
    TRAINING_PAIRS: 288,
    TRAINING_PAIRS_SOURCES: 288,
    TEASER: 384,
}
assert all(WIDTH[name] >= MIN_DPI * PRINTED[name] for name in PRINTED)
TEST_ASPECT = 4 / 3  # width over height of a test picture; the other crops are square
logger = logging.getLogger(__name__)
STEM = {
    CAPTIONS: "qual_test",
    SELECTED: "qual_sel",
    RERENDERED: "qual_pair",
    TRAINING_PAIRS: "qual_multi",
    TRAINING_PAIRS_SOURCES: "qual_spair",
}
FRAGMENT = {
    CAPTIONS: "fig_qual_captions",
    SELECTED: "fig_qual_selected",
}
FRAGMENT_OF = {
    **FRAGMENT,
    RERENDERED: "fig_qual_pairs",
    TRAINING_PAIRS: "fig_qual_multi",
    TRAINING_PAIRS_SOURCES: "fig_s_pairs_sources",
    TEASER: "fig_teaser",
}
SOURCES_TABLE = "examples_sources"  # the picks of the supplement's pairs figure


def _by_example(rows: Sequence[Row], figure: str) -> list[list[Row]]:
    """The rows of a figure of a table of picks, by example."""
    groups: dict[int, list[Row]] = {}
    for row in rows:
        if row["figure"] == figure:
            groups.setdefault(row["example"], []).append(row)
    return [groups[number] for number in sorted(groups)]


def _rows(ctx: BuildContext, figure: str) -> list[list[Row]]:
    """The rows of a figure of ``examples.csv``, by example."""
    return _by_example(ctx.tables["examples"], figure)


def _slot(rows: Sequence[Row], slot: str) -> Row:
    (row,) = [row for row in rows if row["slot"] == slot]
    return row


def _crop(
    ctx: BuildContext, row: Row, aspect: float, figure: str, name: str, log: list[Row]
) -> bytes:
    """The picture of a row of ``examples.csv`` as a JPEG crop of the figure's width (its SHA-256
    is checked). ``log`` gets a row of the crop: the pixels the source crop has, the pixels
    written, the effective dpi at the printed width and whether the source was resampled up."""
    image = read_image(
        ctx.records, row["picture_file"], row["picture_sha256"], record="examples.csv"
    )
    width, had = WIDTH[figure], source_width(image, aspect)
    log.append(
        {
            "file": name,
            "source_px": had,
            "written_px": width,
            "printed_in": PRINTED[figure],
            "dpi": round(width / PRINTED[figure], 1),
            "upsampled": had < width,
        }
    )
    if had < width:
        logger.info("%s: the source crop of %d px is resampled up to %d px", name, had, width)
    return jpeg(crop(image, aspect, width))


def _logged(figure: str, log: list[Row]) -> dict[str, list[Row]]:
    """The table of the crops of an output: ``figures/crops_<output>.csv``."""
    return {f"figures/crops_{FRAGMENT_OF[figure]}": log}


def _spans(cell: str | None) -> list[tuple[int, int]]:
    """The spans of a ``marked_spans`` cell (``start-end;start-end``)."""
    pairs = [part.split("-") for part in cell.split(";")] if cell else []
    return [(int(start), int(end)) for start, end in pairs]


def _caption_figure(ctx: BuildContext, figure: str) -> Built:
    """Test images with the reference and the caption of every arm of the figure's pick."""
    stem, examples, binaries, log = STEM[figure], [], {}, []
    groups = _rows(ctx, figure)
    arms = [row["arm"] for row in groups[0] if row["role"] == "prediction"]
    for number, rows in enumerate(groups):
        name = f"figures/{stem}{number}.jpg"
        binaries[name] = _crop(ctx, _slot(rows, "image"), TEST_ASPECT, figure, name, log)
        predictions = [_slot(rows, arm) for arm in arms]
        examples.append(
            {
                "reference": _slot(rows, "reference")["text"],
                "outcome": _slot(rows, "image")["outcome"],
                "captions": [(row["text"], _spans(row["marked_spans"])) for row in predictions],
            }
        )
    text = captions_fragment(
        examples, [title(arm) for arm in arms], stem, lettered=figure == SELECTED
    )
    return Built(
        texts={f"figures/{FRAGMENT[figure]}.tex": text}, files=binaries, tables=_logged(figure, log)
    )


def fig_qual_captions(ctx: BuildContext) -> Built:
    return _caption_figure(ctx, CAPTIONS)


def fig_qual_selected(ctx: BuildContext) -> Built:
    return _caption_figure(ctx, SELECTED)


def fig_qual_pairs(ctx: BuildContext) -> Built:
    """Re-rendered captions: the pool picture and the render side by side, with the SigLIP2
    cosine of each to the caption."""
    stem, examples, binaries, log = STEM[RERENDERED], [], {}, []
    for number, rows in enumerate(_rows(ctx, RERENDERED)):
        pool, render = _slot(rows, "sd"), _slot(rows, "render")
        for row in (pool, render):
            name = f"figures/{stem}{number}_{file_suffix(row['picture_kind'])}.jpg"
            binaries[name] = _crop(ctx, row, 1.0, RERENDERED, name, log)
        examples.append(
            {
                "text": _slot(rows, "caption")["text"],
                "sd": pool["siglip2"],
                "render": render["siglip2"],
                "labels": (pool["picture_kind"], render["picture_kind"]),
            }
        )
    text = rerendered_fragment(examples, stem)
    return Built(
        texts={"figures/fig_qual_pairs.tex": text}, files=binaries, tables=_logged(RERENDERED, log)
    )


def _pair_examples(
    ctx: BuildContext, groups: list[list[Row]], figure: str, log: list[Row]
) -> tuple[list[dict], dict[str, bytes]]:
    """The examples of a training-pairs figure (the caption, its source and its pictures as
    ``(relation, kind)``) and the crops of their pictures, own pictures first."""
    stem, examples, binaries = STEM[figure], [], {}
    for number, rows in enumerate(groups):
        shown = [row for row in rows if row["role"] == PICTURE]
        for j, row in enumerate(shown):
            name = f"figures/{stem}{number}_{j}.jpg"
            binaries[name] = _crop(ctx, row, 1.0, figure, name, log)
        caption = _slot(rows, "caption")
        examples.append(
            {
                "source": source_title(caption["source"]),
                "text": caption["text"],
                "pictures": [(row["relation"], row["picture_kind"]) for row in shown],
            }
        )
    return examples, binaries


def fig_qual_multi(ctx: BuildContext) -> Built:
    """Captions of the main arm with every picture it pairs them with, own pictures first."""
    log: list[Row] = []
    examples, binaries = _pair_examples(ctx, _rows(ctx, TRAINING_PAIRS), TRAINING_PAIRS, log)
    text = pairs_fragment(examples, STEM[TRAINING_PAIRS])
    return Built(
        texts={"figures/fig_qual_multi.tex": text},
        files=binaries,
        tables=_logged(TRAINING_PAIRS, log),
    )


def fig_s_pairs_sources(ctx: BuildContext) -> Built:
    """The supplement's training pairs: random captions of the main arm in every caption source
    the rule names, each with every picture the arm pairs it with, own pictures first; the picks
    are the table ``examples_sources``."""
    picked = source_pair_rows(ctx)
    log: list[Row] = []
    groups = _by_example(picked, TRAINING_PAIRS_SOURCES)
    examples, binaries = _pair_examples(ctx, groups, TRAINING_PAIRS_SOURCES, log)
    text = sources_fragment(examples, STEM[TRAINING_PAIRS_SOURCES])
    return Built(
        texts={"figures/fig_s_pairs_sources.tex": text},
        files=binaries,
        tables={SOURCES_TABLE: picked, **_logged(TRAINING_PAIRS_SOURCES, log)},
    )


def _teaser_role(slot: str) -> str:
    """The role part of a teaser crop's name: ``own``, ``rel<j>``, ``sync`` or ``reused``."""
    if slot.startswith("own"):
        return "own"
    return "rel" + slot.removeprefix("related") if slot.startswith("related") else slot


def fig_teaser(ctx: BuildContext) -> Built:
    """The crops of the teaser and framework figures: the caption's own pictures, the pictures of
    related captions, the picture SynC pairs it with and SynC's most reused picture."""
    binaries, log = {}, []
    for row in (row for rows in _rows(ctx, TEASER) for row in rows if row["role"] == PICTURE):
        name = f"figures/tz_{_teaser_role(row['slot'])}_{file_suffix(row['picture_kind'])}.jpg"
        binaries[name] = _crop(ctx, row, 1.0, TEASER, name, log)
    return Built(files=binaries, tables=_logged(TEASER, log))


_OUTPUTS: dict[str, tuple[Callable[[BuildContext], Built], tuple[str, ...]]] = {
    "fig_teaser": (
        fig_teaser,
        (
            "figures/tz_own_<kind>.jpg",
            "figures/tz_rel<j>_<kind>.jpg",
            "figures/tz_sync_<kind>.jpg",
            "figures/tz_reused_<kind>.jpg",
        ),
    ),
    "fig_qual_captions": (
        fig_qual_captions,
        ("figures/fig_qual_captions.tex", "figures/qual_test<k>.jpg"),
    ),
    "fig_qual_selected": (
        fig_qual_selected,
        ("figures/fig_qual_selected.tex", "figures/qual_sel<k>.jpg"),
    ),
    "fig_qual_pairs": (
        fig_qual_pairs,
        ("figures/fig_qual_pairs.tex", "figures/qual_pair<k>_<kind>.jpg"),
    ),
    "fig_qual_multi": (
        fig_qual_multi,
        ("figures/fig_qual_multi.tex", "figures/qual_multi<k>_<j>.jpg"),
    ),
}
# The supplement's pairs figure needs the main arm's pairs in every caption source of the paper
# (a smoke study of fewer sources leaves it out) and reads their records itself.
SOURCES_NEEDS = tuple(Need(source, MAIN_CAPTIONER, (MAIN,)) for source in PAPER_SOURCES)
SOURCES_READS = ("captions", "images", "pairing_summary", "pairing_pairs", "pairing_renders")
PICTURE_OUTPUTS = (
    Output("examples", ("examples.csv",), NEEDS, READS, build_examples),
    *(
        Output(name, (*files, f"figures/crops_{name}.csv"), NEEDS, (), builder)
        for name, (builder, files) in _OUTPUTS.items()
    ),
    Output(
        "fig_s_pairs_sources",
        (
            f"{SOURCES_TABLE}.csv",
            "figures/fig_s_pairs_sources.tex",
            "figures/qual_spair<k>_<j>.jpg",
            "figures/crops_fig_s_pairs_sources.csv",
        ),
        SOURCES_NEEDS,
        SOURCES_READS,
        fig_s_pairs_sources,
    ),
)
