"""The content table: what the generated captions of the COCO-trained models say, for the arms
of the component question.

Every number is a field of ``results_long`` (BLEU-4), ``spice_parts`` (the SPICE precision and
recall of all tuples and the F of four categories), the three-seed mean
in points, one decimal.
"""

from __future__ import annotations

from .errors import MissingCellError
from .latex import row
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    MAIN,
    MAIN_CAPTIONER,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PCMNET,
    SYNC,
)
from .study import Need
from .table_arms import block_label
from .table_kit import MIDRULE, Readings, number, pick, shaded, table_of, tabular, written

BLEU = "Bleu_4"
# (category, part) of the SPICE columns: precision and recall of all tuples, F of four categories.
SPICE_COLUMNS = (
    ("All", "precision", "P"),
    ("All", "recall", "R"),
    ("Object", "f", "Obj."),
    ("Attribute", "f", "Attr."),
    ("Color", "f", "Color"),
    ("Cardinality", "f", "Card."),
)
CONTENT_ARMS = (PCMNET, SYNC, ON_POOL, NO_RENDERS, MAIN, ONE_IMAGE)


def _spice(
    table: list[dict], name: str, label: str, header: str, arm: str, category: str, part: str
) -> float:
    """The mean SPICE ``part`` of ``category`` of an arm on the COCO test (a category with no
    tuple in any test image has none)."""
    found = pick(
        name,
        table,
        label,
        header,
        profile=COCO,
        captioner=MAIN_CAPTIONER,
        arm=arm,
        benchmark=COCO,
        seed="mean",
        category=category,
    )[part]
    if found is None:
        raise MissingCellError(name, label, header, where=f"no {category} tuple in the test images")
    return found


def tab_content(ctx: BuildContext) -> Built:
    """B@4, the SPICE precision and recall and the F of four categories of every arm
    of the ladder on the COCO test."""
    name = "tab_content"
    readings = Readings.of(table_of(ctx, "results_long"))
    spice = table_of(ctx, "spice_parts")
    last = 2 + len(SPICE_COLUMNS)
    top = (
        r"\multirow{2}{*}{Method}",
        r"\multirow{2}{*}{B@4}",
        rf"\multicolumn{{{len(SPICE_COLUMNS)}}}{{c}}{{SPICE}}",
    )
    lines = [
        " & ".join(top) + r" \\",
        rf"\cmidrule(lr){{3-{last}}}",
        " & & " + " & ".join(header for *_, header in SPICE_COLUMNS) + r" \\",
        MIDRULE,
    ]
    for arm in CONTENT_ARMS:
        label = block_label(arm)
        bleu = readings.points(
            name,
            label,
            "B@4",
            profile=COCO,
            captioner=MAIN_CAPTIONER,
            arm=arm,
            domain=COCO,
            metric=BLEU,
        )
        parts = [
            _spice(spice, name, label, header, arm, category, part)
            for category, part, header in SPICE_COLUMNS
        ]
        cells = [number(bleu, 1), *(number(value, 1) for value in parts)]
        if arm == ONE_IMAGE:
            lines.append(MIDRULE)
        lines.append(shaded(arm, row([label, *cells])))
    return written(name, tabular("l c " + "c" * len(SPICE_COLUMNS), lines))


OUTPUTS = (
    Output(
        "tab_content",
        ("tables/tab_content.tex",),
        (
            Need(
                COCO,
                MAIN_CAPTIONER,
                CONTENT_ARMS,
                (COCO,),
                metrics=(BLEU, "SPICE"),
                extended=True,
            ),
        ),
        (),
        tab_content,
    ),
)
