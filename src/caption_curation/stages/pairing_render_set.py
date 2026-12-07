"""The pairing stage's render set: which captions an arm renders, in image order, from the products
of the earlier stages (the ranking and pilot of stage 03, the caption texts, the best SD round-trip
score of stage 02), the renders themselves in the arm's bank and the ``renders.npz`` columns that
identify them."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.pairs import kept_count
from ..recipes import SelectionRecipe
from ..render.draw import render_generation
from ..selection.priority import PrioritySelection, priority_selection
from ..selection.score import random_ranking
from ..utils.integrity import int64_sha256, require
from ..utils.io import load_npz, read_json, save_npz, write_json
from . import layout
from .pairing_inputs import Inputs
from .renders import ensure_and_verify_renders, render_bank


@dataclass(frozen=True)
class RenderSet:
    rows: np.ndarray  # [num_renders] caption rows in image order (image row = pool size + position)
    # the fields the stage summary's ``pool`` adds for the set: how the groups of a ``priority`` set
    # are filled (empty for the other selectors)
    record: dict = field(default_factory=dict)


def render_set(ctx: RunContext, selection: SelectionRecipe, texts: Sequence[str]) -> RenderSet:
    """The captions the arm renders, in image order.

    ``random``: the first captions of one seeded permutation; ``priority``: the pilot (ascending), a
    poorly matched group and then the long captions, each in the order of stage 03, up to the
    share (``selection.priority``); ``none``: no render. The share is the recipe's. A smaller share
    gives a prefix of a larger one for ``random``; the long-caption class of ``priority`` follows
    the share, so the sets of different shares do not nest beyond the pilot and the poorly matched
    group."""
    num_captions = len(texts)
    if not selection.renders:
        return RenderSet(np.empty(0, dtype=np.int64))
    if selection.selector == "random":
        count = kept_count(num_captions, selection.share)
        return RenderSet(random_ranking(num_captions, ctx.config.selection.random_seed)[:count])
    return priority_set(ctx, selection, texts)


def group_server(
    ctx: RunContext, selection: SelectionRecipe, texts: Sequence[str], best: np.ndarray
) -> Callable[[np.ndarray], PrioritySelection]:
    """The groups of ``selection`` served from any order of the captions: the pilot of stage 03, the
    texts, the best SD round-trip scores ``best`` and the settings are bound, the order is the
    argument. ``priority_set`` serves the learned order of stage 03; the analysis of the selection
    serves random orders, to measure what the groups alone give."""
    settings = ctx.config.selection
    pilot = stage_pilot(ctx)

    def serve(order: np.ndarray) -> PrioritySelection:
        return priority_selection(
            order,
            pilot,
            texts,
            best,
            share=selection.share,
            poor_match_share=settings.poor_match_share,
            poor_match_pool_share=settings.poor_match_pool_share,
        )

    return serve


def priority_set(ctx: RunContext, selection: SelectionRecipe, texts: Sequence[str]) -> RenderSet:
    """The groups of a ``priority`` render set from the products of the earlier stages, and the
    record of what the set is made of (the sizes of its groups, how much of the long-caption class
    and of the poorly matched pool it holds, the stage-03 order it used and the settings)."""
    settings = ctx.config.selection
    num_captions = len(texts)
    order = learned_order(ctx, num_captions)
    best = best_round_trip(ctx, num_captions)
    groups = group_server(ctx, selection, texts, best)(order)
    rendered = np.zeros(num_captions, dtype=bool)
    rendered[groups.rows] = True
    long, pool = groups.is_long, groups.in_poor_match_pool
    record = {
        "priority": {
            **groups.sizes(),
            "order_sha256": int64_sha256(order),
            "long_caption_min_words": groups.min_words,
            "long_class_captions": int(long.sum()),
            "long_class_rendered": int((long & rendered).sum()),
            "long_class_share_rendered": float((long & rendered).sum() / long.sum())
            if long.any()
            else None,
            "poor_match_pool_captions": int(pool.sum()),
            "poor_match_pool_rendered": int((pool & rendered).sum()),
            "poor_match_pool_max_score": float(best[pool].max()) if pool.any() else None,
            "poor_match_share": settings.poor_match_share,
            "poor_match_count": groups.poor_match_count,
            "poor_match_pool_share": settings.poor_match_pool_share,
        }
    }
    return RenderSet(groups.rows, record)


def stage_pilot(ctx: RunContext) -> np.ndarray:
    """The pilot rows of stage 03. Stage 03 drew the pilot once per source: ``[selection]
    pilot_size`` must be its size."""
    pilot = np.load(layout.selection_dir(ctx) / layout.PILOT / layout.PILOT_ROWS)
    pilot_size = ctx.config.selection.pilot_size
    require(
        pilot_size == len(pilot),
        f"{ctx.method} asks for a pilot of {pilot_size} captions, stage 03 drew {len(pilot)}",
        repair="A pilot is drawn once per source: use [selection] pilot_size or select again",
    )
    return pilot


def learned_order(ctx: RunContext, num_captions: int) -> np.ndarray:
    """The learned order of stage 03: every caption row, best first."""
    order = np.load(layout.selection_dir(ctx) / layout.RANKING / layout.RANKING_FILE)
    require(
        len(order) == num_captions,
        "The ranking of stage 03 does not cover this source's captions",
        repair="Rerun stage 03 (selection)",
    )
    return order


def best_round_trip(ctx: RunContext, num_captions: int) -> np.ndarray:
    """The best round-trip score among the SD candidates of every caption (stage 02's
    ``caption_best.npz``)."""
    best = load_npz(ctx.require("features_assignment") / layout.CAPTION_BEST)["best_score"]
    require(
        len(best) == num_captions,
        "The best round-trip scores of stage 02 do not cover this source's captions",
        repair="Rerun stage 02 (features_assignment)",
    )
    return best


def render_identity(ctx: RunContext, renderer: str) -> dict:
    """The recipe of the renders the arm pools (the bank's pictures are only valid for it): the
    renderer, its generation settings (the SD1.4 redraw includes its own seed stream) and the
    quantized transformer file of the FLUX stack."""
    settings, execution = render_generation(ctx.config, renderer)
    return {
        "renderer": renderer,
        "settings": dataclasses.asdict(settings),
        "transformer": [
            execution.transformer_variant,
            execution.transformer_repo,
            execution.transformer_revision,
            execution.transformer_file,
        ],
    }


def prepare_renders(ctx: RunContext, inputs: Inputs, rows: np.ndarray, renderer: str) -> dict:
    """The renders of the set are in the arm's bank (drawn when missing), the gate R sample of
    *their* bytes is checked, ``renders.npz`` lists the set and ``features/`` is the bank view."""
    record = ctx.output / "renders.json"
    if record.is_file() and (ctx.output / layout.FEATURES / "index.json").is_file():
        return read_json(record)
    report = None
    bank = render_bank(ctx, renderer) if len(rows) else None
    if bank is not None:
        report = ensure_and_verify_renders(ctx, bank, rows, inputs.captions, renderer)
    columns = render_columns(ctx, rows, inputs.pool_images, renderer)
    save_npz(ctx.output / layout.RENDER_ROWS, compressed=True, **columns)
    if bank is not None:
        bank.view(rows, ctx.output / layout.FEATURES)
    else:
        FeatureStore(ctx.output / layout.FEATURES).save()  # an empty view: no render
    write_json(record, {"renders": len(rows), "renderer": renderer, "ensure": report})  # last
    return read_json(record)


def render_columns(
    ctx: RunContext, rows: np.ndarray, pool_images: int, renderer: str
) -> dict[str, np.ndarray]:
    """The columns of ``renders.npz``: the set in image order with the bank's identity of each
    render (the audit and the paper read the pictures through them)."""
    columns = {
        "caption_row": rows,
        "image_row": pool_images + np.arange(len(rows), dtype=np.int64),
    }
    if len(rows):
        bank = render_bank(ctx, renderer)
        bank_rows = bank.rows_of(rows)
        require(
            bool((bank_rows >= 0).all()),
            "A selected caption has no render in the bank",
            repair="Rerun the stage: it draws the missing renders",
        )
        columns["image_id"] = bank.column("image_id")[bank_rows]
        columns["sha256"] = bank.column("sha256")[bank_rows]
    else:  # an arm without renders still has every column (the audit reads them by name)
        columns["image_id"] = np.empty(0, dtype="<U1")
        columns["sha256"] = np.empty(0, dtype="<U64")
    return columns
