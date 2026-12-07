"""What the pairing stage reads: the source's captions and pool, the limits SynC's pairs give the
arm, and the arm's resolved recipe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..context import RunContext
from ..data.pairs import kept_count
from ..data.tables import CaptionTable
from ..recipes import PairingRecipe
from ..registry import method_spec
from ..utils.integrity import ordered_strings_sha256, require
from . import layout

# # Identity string of stored products (it enters the front-end key): change it only with what the
# front end stores.
SCHEMA = "pairing-v1"


@dataclass(frozen=True)
class Inputs:
    captions: CaptionTable
    captions_sha256: str  # the texts in order
    pool_sha256: str  # the SD pool's pixels order
    pool_images: int
    stage02: Path
    min_score: float  # SynC's lowest kept round-trip score: the exit line of the first flow
    keep_count: int  # SynC's pair count: the number of first-flow pairs to keep


def load_inputs(ctx: RunContext) -> Inputs:
    captions, pool = layout.pool_tables(ctx)
    stage02 = ctx.require("features_assignment")
    return Inputs(
        captions,
        ordered_strings_sha256(captions.texts),
        pool.pixels_order_sha256(),
        len(pool),
        stage02,
        layout.sync_min_score(stage02),
        kept_count(len(captions), ctx.config.sync.keep_ratio),
    )


def recipe_of(ctx: RunContext) -> PairingRecipe:
    """The arm's recipe."""
    recipe = method_spec(ctx.method).pairing
    require(
        recipe is not None,
        f"{ctx.method} has no pairing recipe (its pairs come from stage 02)",
        repair="Run the pairing stage for a registered render arm",
    )
    return recipe


def pilot_size_of(ctx: RunContext) -> int | None:
    """The size of the pilot the arm's render set contains (``[selection] pilot_size``); None for
    an arm that reads no pilot."""
    return ctx.config.selection.pilot_size if recipe_of(ctx).selection.needs_selection else None
