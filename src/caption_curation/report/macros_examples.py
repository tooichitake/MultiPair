"""Macros of the example figures, read from ``examples.csv``: the number the teaser prints (the
captions that share SynC's most reused picture), how many examples each qualitative figure shows
and the CIDEr margin the selected test images meet in every seed (the registered rule's, which the
report checks against the per-image CIDEr)."""

from __future__ import annotations

from .examples_rules import CAPTIONS, RERENDERED, SELECTED, TEASER, TRAINING_PAIRS
from .macro_kit import F0, derived, record, rows
from .numbers import Macro

# the slot every example of a figure has exactly once
COUNTED = (
    ("examplesCaptions", CAPTIONS, "image"),
    ("examplesTrainingPairs", TRAINING_PAIRS, "caption"),
    ("examplesRerendered", RERENDERED, "caption"),
)

MACROS: tuple[Macro, ...] = (
    record("teaserOtherCaptions", F0, "examples", "other_captions", figure=TEASER, slot="reused"),
    *(
        derived(name, F0, "distinct", rows("examples", "example", figure=figure, slot=slot))
        for name, figure, slot in COUNTED
    ),
    derived(
        "qualCiderMargin",
        F0,
        "smallest_of",
        rows("examples", "cider_margin", figure=SELECTED, slot="image"),
    ),
)
