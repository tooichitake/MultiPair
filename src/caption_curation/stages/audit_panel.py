"""The panels of stage 07 that are built from pairs: where the pictures of an arm's image index are
(``arm_pictures``) and the arm's strata and items (``arm_panel``).

A panel is a function of the arm's pairs, the control's pairs and the seed alone (``audit.panel``),
so it does not depend on which other arms are audited with it.
"""

from __future__ import annotations

import numpy as np

from ..audit.panel import PanelItem, Pictures, panel_items, panel_strata, picture_index
from ..config import AuditConfig
from ..context import RunContext
from ..data.pairs import RENDER, Pairs
from ..data.tables import CaptionTable, ImageTable
from ..registry import method_spec
from ..utils.integrity import require
from ..utils.io import load_npz
from . import layout
from .renders import render_bank


def arm_pictures(ctx: RunContext, method: str, pairs: Pairs, pool: ImageTable) -> Pictures:
    """The pictures of an arm's image index: the pool, then (for an arm whose pairs show renders)
    the renders listed by the pairing stage's ``renders.npz``, each found in the arm's render bank
    by the caption it was drawn from. A render is named by the SHA-256 of its file, so the pair is
    the same pair whichever arm holds it."""
    if not bool((pairs.origin == RENDER).any()):
        return picture_index(pool)
    listing = ctx.require("pairing", method) / layout.RENDER_ROWS
    require(
        listing.is_file(),
        f"The pairing of {method} shows renders but has no {layout.RENDER_ROWS}",
        repair=f"Rerun the pairing stage of {method}",
    )
    columns = load_npz(listing)
    caption_rows = np.asarray(columns["caption_row"], dtype=np.int64)
    image_rows = np.asarray(columns["image_row"], dtype=np.int64)
    digests = [str(value) for value in columns["sha256"]]
    require(
        bool((image_rows == len(pool) + np.arange(len(caption_rows))).all()),
        f"{layout.RENDER_ROWS} of {method} does not list its renders after the "
        f"{len(pool)} pool pictures",
        repair=f"Rerun the pairing stage of {method}",
    )
    # The pairs and the listing must agree on which pictures are renders (a corrupt or stale
    # pairing would otherwise rate a pool picture as a render, or the reverse).
    require(
        bool(((pairs.image_row >= len(pool)) == (pairs.origin == RENDER)).all())
        and int(pairs.image_row.max()) < len(pool) + len(caption_rows),
        f"The pairs of {method} use a render that {layout.RENDER_ROWS} does not list",
        repair=f"Rerun the pairing stage of {method}",
    )
    recipe = method_spec(method).pairing
    if recipe is None:
        raise ValueError(f"{method} has no renders, so no render bank")
    bank = render_bank(ctx, recipe.renderer)
    bank_rows = bank.rows_of(caption_rows)
    require(
        bool((bank_rows >= 0).all()),
        f"{int((bank_rows < 0).sum())} renders of {method} are not in the render bank",
        repair="Rerun the pairing stage, which renders what the arm needs",
    )
    require(
        [str(value) for value in bank.column("sha256")[bank_rows]] == digests,
        f"The renders of {method} differ from the render bank (SHA-256 of the pictures)",
        repair="Rerun the pairing stage of the arm; a bank picture is never replaced",
    )
    paths = []
    for row in caption_rows:
        path = bank.image_path(int(row))
        paths.append(str(path.relative_to(ctx.root) if path.is_relative_to(ctx.root) else path))
    return picture_index(pool, paths, digests)


def arm_panel(
    ctx: RunContext,
    method: str,
    pairs: Pairs,
    control: Pairs | None,
    captions: CaptionTable,
    pictures: Pictures,
    *,
    sample_pairs: int,
    render_pairs: int,
) -> tuple[dict, list[PanelItem]]:
    """The strata and items of ``method``'s panel: its pairs, the control's pairs of the same
    captions, ``sample_pairs`` and ``render_pairs`` as the counts of the two strata."""
    control_method = None if control is None else ctx.config.audit.control
    strata = panel_strata(
        pairs,
        control,
        sample_pairs=sample_pairs,
        render_pairs=render_pairs,
        seed=ctx.config.audit.seed,
        num_captions=len(captions),
    )
    return strata, panel_items(method, control_method, pairs, control, strata, captions, pictures)


def control_of(config: AuditConfig, method: str) -> str | None:
    """The control arm of ``method``'s audit (``[audit] control``); none for the control's own."""
    return None if config.control == method else config.control
