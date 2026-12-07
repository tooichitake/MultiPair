"""The hyper-parameter table (``tab_hyperparameters``): the hyper-parameters of the method and
of the training recipes.

Every number is a value of ``hyperparameters.csv`` (the resolved configuration of the COCO profile
of a captioner, with the values the run derived from the data), of the main arm's ``selection`` and
``pairs`` records or of the published recipe of the baseline captioner (``literature.csv``): no
hyper-parameter is typed here, only the words around it (``tables_hyperparameter_rows``). The rows
and their order are the paper's; every captioner but the first has a block of its own
(the recipe of its profile).
"""

from __future__ import annotations

from typing import Any

from ..registry import CAPTIONER_NAMES
from .latex import escape, heading, row
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, MAIN, MAIN_CAPTIONER
from .study import Need
from .table_arms import captioner_title
from .table_kit import MIDRULE, pick, published_rows, table_of, tabular, written
from .tables_hyperparameter_rows import (
    BASELINE_RECIPE,
    OTHER_RECIPE,
    PAIRING,
    RECIPE,
    RENDERING,
    Entry,
    Setup,
)


def _settings(ctx: BuildContext, captioner: str) -> dict[tuple[str, str], Any]:
    return {
        (item["section"], item["key"]): item["value"]
        for item in table_of(ctx, "hyperparameters")
        if item["profile"] == COCO and item["captioner"] == captioner
    }


def _published(ctx: BuildContext, captioner: str) -> dict[str, Any]:
    """The published recipe of a captioner (the ``recipe`` rows of the text table) by name."""
    label = captioner_title(captioner)
    return {
        key[1]: value
        for item in published_rows(table_of(ctx, "literature"), "text")
        if item.label == label
        for key, value in item.values.items()
        if key[0] == RECIPE
    }


def _extras(ctx: BuildContext) -> dict[str, Any]:
    selection = pick(
        "tab_hyperparameters",
        table_of(ctx, "selection"),
        "selection",
        "recipe",
        profile=COCO,
        arm=MAIN,
        group="all",
    )
    pairs = pick(
        "tab_hyperparameters",
        table_of(ctx, "pairs"),
        "pairs",
        "other pictures",
        profile=COCO,
        arm=MAIN,
    )
    published = _published(ctx, MAIN_CAPTIONER)
    return {
        "share": selection["recipe_share"],
        "features": selection["features"],
        "other_pictures": pairs["other_pictures_per_caption"],
        "published_warmup": published.get("warmup_steps"),
        "published_batch": published.get("batch_size"),
    }


def _release(ctx: BuildContext, captioner: str) -> dict[str, Any]:
    """The training length of the captioner's release, in epochs (the original recipe row)."""
    return {"published_epochs": _published(ctx, captioner).get("epochs")}


def tab_hyperparameters(ctx: BuildContext) -> Built:
    """The method's settings once and the recipe of every captioner, in blocks."""
    extras = _extras(ctx)
    method = Setup(
        MAIN_CAPTIONER, _settings(ctx, MAIN_CAPTIONER), extras | _release(ctx, MAIN_CAPTIONER)
    )
    blocks: list[tuple[str, tuple[Entry, ...], Setup]] = [
        ("Selective re-rendering", RENDERING, method),
        ("Multi-image pairing", PAIRING, method),
        (f"Training of {captioner_title(MAIN_CAPTIONER)}", BASELINE_RECIPE, method),
    ]
    for name in CAPTIONER_NAMES:
        if name != MAIN_CAPTIONER:
            blocks.append(
                (
                    f"Training of {captioner_title(name)}",
                    OTHER_RECIPE,
                    Setup(name, _settings(ctx, name), extras | _release(ctx, name)),
                )
            )
    lines = ["Item & Setting \\\\", MIDRULE]
    for position, (name, entries, setup) in enumerate(blocks):
        lines += [MIDRULE] if position else []
        lines.append(heading(2, escape(name)))
        lines += [row([label, render(setup)]) for label, render in entries]
    spec = r"l>{\raggedright\arraybackslash}p{0.6\columnwidth}"
    return written("tab_hyperparameters", tabular(spec, lines))


OUTPUTS = (
    Output(
        "tab_hyperparameters",
        ("tables/tab_hyperparameters.tex",),
        (
            Need(COCO, MAIN_CAPTIONER, (MAIN,)),
            *(Need(COCO, name, (MAIN,)) for name in CAPTIONER_NAMES if name != MAIN_CAPTIONER),
        ),
        (),
        tab_hyperparameters,
    ),
)
