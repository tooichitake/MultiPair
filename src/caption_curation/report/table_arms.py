"""The arms and captioners the tables of the paper name, read from the registry.

A table module never spells an arm or a captioner: it asks this module, which derives the rows from
the registered recipes and titles (``registry``), so a renamed arm changes the registry and nothing
here. The row labels are the registry's titles.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..registry import (
    CAPTIONERS,
    METHOD_NAMES,
    METHODS,
    method_spec,
    method_title,
)
from .latex import escape
from .paper_layout import (
    FULL,
    MAIN,
    NO_PRICE,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PCMNET,
    RANDOM,
    REDRAW,
    RELATED_ONE,
    RELATED_TWO,
    SYNC,
)


def captioner_title(name: str) -> str:
    return next(spec.title for spec in CAPTIONERS if spec.name == name)


# The arms the tables print under a name other than their registry title (a title enters the
# identity of a profile and the protocol record, so the registry keeps it): the paper's own names.
PRINTED = {
    ON_POOL: f"{method_title(SYNC)} on the extended pool",
    NO_RENDERS: "Multi-image pairing, original pool",
    NO_PRICE: "w/o reuse penalty",
    FULL: "All captions re-rendered",
    REDRAW: "SD v1.4 generator",
    ONE_IMAGE: "One-image control",
    RELATED_ONE: "Up to one related image",
    RELATED_TWO: "Up to two related images",
}


def title(arm: str) -> str:
    """The name of an arm in a table, as LaTeX text: the paper's name where it differs from the
    registry title (``PRINTED``), else the registry title."""
    return escape(PRINTED.get(arm, method_title(arm)))


def refinement(arm: str) -> str:
    """The row label of a core arm in a block of reproduced rows: the source's own pairs plain, each
    refinement of them as ``\\quad + <title>`` (as the published rows of a plug-in method)."""
    return title(arm) if arm == PCMNET else rf"\quad + {title(arm)}"


def plus(arm: str) -> str:
    """A core arm's label in a column of methods: the source's own pairs plain, a refinement of
    them as ``+ <title>``."""
    return title(arm) if arm == PCMNET else f"+ {title(arm)}"


def in_order(arms: Sequence[str]) -> list[str]:
    """``arms`` in the registry's order (the order of the plan and of the supplementary tables)."""
    return sorted(arms, key=METHOD_NAMES.index)


def has_renders(arm: str) -> bool:
    """The arm's pool holds re-rendered images (the source's own pairs and SynC's have none)."""
    recipe = method_spec(arm).pairing
    return recipe is not None and recipe.selection.renders


def trained_arms() -> tuple[str, ...]:
    """The arms the COCO profiles of the paper train (the control arms of the sampling question
    among them, under the protocol record of their own), in the registry's order: the two baselines
    and every arm with a recipe (the reuse-penalized flow is a product of stage 02 that no profile
    trains)."""
    return tuple(
        spec.name for spec in METHODS if spec.pairing is not None or spec.name in (PCMNET, SYNC)
    )


# The one block of the COCO-trained models, in the order every table that lists them uses: the
# source's own pairs and the ladder from SynC to the main arm, then the variants (the names of the
# design table), then the control arms.
BLOCK = (
    PCMNET,
    SYNC,
    ON_POOL,
    NO_RENDERS,
    MAIN,
    NO_PRICE,
    RANDOM,
    FULL,
    REDRAW,
    ONE_IMAGE,
    RELATED_ONE,
    RELATED_TWO,
)
LADDER = {
    ON_POOL: r"\quad + selective re-rendering",
    NO_RENDERS: r"\quad + multi-image pairing",
    MAIN: rf"\quad + both ({method_title(MAIN)})",
}


def in_block(arms: Sequence[str]) -> list[str]:
    """``arms`` in the order of the block of COCO-trained models (``BLOCK``)."""
    return sorted(arms, key=BLOCK.index)


def block_label(arm: str) -> str:
    """The row name of a COCO-trained model in every table that lists them: SynC, the three
    steps of the ladder from it to the main arm (``LADDER``), then the variants and the control
    arms by their names in the design table (``title``)."""
    return LADDER.get(arm, title(arm))
