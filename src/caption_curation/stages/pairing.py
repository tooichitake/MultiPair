"""Stage 04: one arm's training pairs over the SD pictures plus the renders the arm selects.

The arm's registry recipe (``registry.PairingRecipe``) says which captions get a render
(``SelectionRecipe``: the ranking of stage 03 served in groups, a seeded random draw, or none; each
with its share of the captions) and which pairs are built (``construction``). The stage

1. resolves the render set (caption rows; image row = SD pool size + position in the set;
   ``pairing_render_set``),
2. makes sure the render bank holds those renders (the COCO bank covers every caption; a new
   source draws the missing ones through ``render.ensure.ensure_renders``) and links their
   features into the arm's ``features/`` (a view of the bank rows, nothing copied),
3. runs the SynC front end over the union pool (bidirectional Top-50, Top-15 candidates, the
   MiniLM round-trip score), once per distinct render set: the arms that share a set share one
   ``front_ends/<key>/`` directory; an arm without renders reads the stage-02 graph
   (``pairing_front_end``),
4. builds the pairs (``pairing_build``: ``pairing.multi_image.build_pairs``: first flow with an exit
   and the Kneedle reuse weight of the arm's own graph, SynC's pair count kept, own and other
   pictures, as many other pictures as the recipe asks for; the construction ``one_image`` then
   repeats the best pair of every caption) and stops on any broken invariant,
5. writes the data-side metrics of the pairs (all, renders, own, other), the exposure of the
   captions (how many pictures each kept caption has and how often it is trained on;
   ``metrics/exposure.csv``, ``summary.json`` ``exposure``), the gate P block of the plan
   (``pairing_metrics``; ``summary.json`` ``gates``) and the render gain: how much closer each
   render of the set is to its caption than the caption's pool picture (SigLIP2 cosine;
   ``metrics/render_gain.npz``, ``summary.json`` ``render_gain``); the arm that renders every
   caption also writes the analysis of the selection (``pairing_analysis``: how much of the gain
   the main arm's set, the random-selection arm's set and the registered orderings capture;
   ``metrics/selection_analysis.json``, ``captured_curve.csv``, ``gain_hist.csv``, ``summary.json``
   ``selection_analysis``).

The arm's recipe also names the renderer (``flux4b``: the FLUX.2-klein-4B bank of the source;
``sd14``: the SD1.4 redraw of the same captions into a bank of their own). ``renders.npz`` (columns
``caption_row``, ``image_row``, ``image_id``, ``sha256``) is what the audit stage reads to find the
arm's render pairs and pictures; ``identity.json`` holds the renderer, so the bank is part of what
the arm was made from.

Outputs (``04_pairing/<arm>/``): ``identity.json``, ``renders.npz`` and ``renders.json``,
``features/`` (+ ``row_map.npy``), ``front_end.json``, ``tradeoff/`` (the weight search),
``first_pass/`` (the first flow's pairs and the kept ones), ``pairing.json`` (the counts and the
invariants), ``pairs.npz`` (training reads it; last), ``summary.json``, ``metrics/`` (with
``render_gain.npz``), ``data_dictionary.json``. Every section is written once and read back on a
restart; the identity binds the directory to the recipe, the settings and the inputs it was made
from.
"""

from __future__ import annotations

import numpy as np

from ..assignment.flow import COST_SCALE, RANK_TIE_BREAK
from ..assignment.knee import WEIGHT_INTERVAL
from ..context import RunContext
from ..data.pairs import Pairs
from ..pairing.construction import PASSES_WITHOUT_OWN_PAIR
from ..recipes import PairingRecipe
from ..selection.priority import PRIORITY_GROUPS
from ..utils.integrity import int64_sha256
from ..utils.io import hash_json, read_json, write_json
from . import layout
from .dictionaries import PAIRING_DICTIONARY
from .layout import bind_identity, check_identity, pool_features
from .pairing_analysis import selection_analysis
from .pairing_build import build
from .pairing_front_end import front_end
from .pairing_inputs import SCHEMA, Inputs, load_inputs, pilot_size_of, recipe_of
from .pairing_metrics import data_metrics, exposure, pairing_gates, render_gain
from .pairing_render_set import prepare_renders, render_identity, render_set

REPAIR = (
    "Use the recipe and settings the arm was started with, or delete the arm's "
    "04_pairing directory (and its training and evaluation) to start it again"
)


def arm_identity(ctx: RunContext, recipe: PairingRecipe, inputs: Inputs, rows: np.ndarray) -> dict:
    """The settings and inputs every product of the arm depends on."""
    config = ctx.config
    selection = {}
    if recipe.selection.selector == "random":
        selection["random_seed"] = config.selection.random_seed
    if recipe.selection.needs_selection:  # the identity of the stage-03 products it ranked from
        selection["stage_03"] = hash_json(read_json(layout.selection_dir(ctx) / "identity.json"))
    if recipe.selection.selector == "priority":  # the settings only this selector reads
        for name in ("poor_match_share", "poor_match_pool_share"):
            selection[name] = getattr(config.selection, name)
    return {
        "schema": SCHEMA,
        "arm": ctx.method,
        "selector": recipe.selection.selector,
        "share": recipe.selection.share,
        "pilot_size": pilot_size_of(ctx),
        "selection": selection,
        "render_rows_sha256": int64_sha256(rows),
        "render_rows": len(rows),
        "construction": recipe.construction,
        "other_pictures_per_caption": recipe.other_pictures,
        "passes_without_an_own_pair": PASSES_WITHOUT_OWN_PAIR,
        "min_score": inputs.min_score,
        "keep_count": inputs.keep_count,
        "renderer": recipe.renderer,
        "render": render_identity(ctx, recipe.renderer),
        "forward_k": config.sync.forward_k,
        "reverse_k": config.sync.reverse_k,
        "score_dtype": config.sync.score_dtype,
        "boundary_tolerance": config.sync.boundary_tolerance,
        "siglip_revision": config.models.siglip_revision,
        "sbert_revision": config.models.sbert_revision,
        "rank_tie_break": RANK_TIE_BREAK,
        "flow_cost_scale": COST_SCALE,
        "weight_interval": list(WEIGHT_INTERVAL),
        "captions_sha256": inputs.captions_sha256,
        "pool_images_sha256": inputs.pool_sha256,
    }


def require_inputs(ctx: RunContext) -> PairingRecipe:
    """What the arm reads must be finished: stage 02 and, when the selection reads its ranking,
    stage 03. Returns the arm's recipe."""
    recipe = recipe_of(ctx)
    ctx.require("features_assignment")
    if recipe.selection.needs_selection:
        ctx.require("selection")
    return recipe


def preflight(ctx: RunContext) -> None:
    """The checks of a start, made before the invocation's receipt exists, so that a refused
    start leaves nothing behind (a finished arm keeps its ``complete`` receipt): the inputs are
    finished (``require_inputs``), the render set can be formed (a pilot that does not fit the
    share, a different pilot than stage 03 drew) and the arm's directory, if it has an identity,
    was made from this recipe, these settings and these inputs."""
    recipe = require_inputs(ctx)
    inputs = load_inputs(ctx)
    rows = render_set(ctx, recipe.selection, inputs.captions.texts).rows
    check_identity(ctx.output, arm_identity(ctx, recipe, inputs, rows), repair=REPAIR)


def run(ctx: RunContext) -> dict:
    recipe = recipe_of(ctx)
    inputs = load_inputs(ctx)
    size = len(inputs.captions)
    with ctx.operation("render_set", selector=recipe.selection.selector):
        selected = render_set(ctx, recipe.selection, inputs.captions.texts)
    rows = selected.rows
    bind_identity(ctx.output, arm_identity(ctx, recipe, inputs, rows), repair=REPAIR)
    store = pool_features(ctx)
    with ctx.operation("renders", renders=len(rows), renderer=recipe.renderer):
        renders = prepare_renders(ctx, inputs, rows, recipe.renderer)
    candidates, scores, front = front_end(ctx, inputs, rows, store, recipe.renderer)
    write_json(ctx.output / "front_end.json", front)
    pairing = build(ctx, recipe, inputs, rows, candidates, scores)
    pairs = Pairs.load(ctx.output / "pairs.npz")
    image_count = inputs.pool_images + len(rows)
    pairs.validate(size, image_count, repeated=recipe.repeats_pairs)
    with ctx.operation("data_metrics", method=ctx.method):
        metrics = data_metrics(ctx, inputs, pairs, image_count)
    with ctx.operation("exposure", pairs=len(pairs)):
        caption_exposure = exposure(ctx, inputs, pairs)
    with ctx.operation("render_gain", renders=len(rows)):
        groups = selected.record.get("priority")
        gain = render_gain(
            ctx,
            store,
            rows,
            groups={t: groups[t] for t in PRIORITY_GROUPS} if groups is not None else None,
        )
    analysis = None  # the arm that renders every caption knows the gain of all of them
    if recipe.selection.needs_selection and recipe.selection.renders_every_caption:
        with ctx.operation("selection_analysis", captions=size):
            analysis = selection_analysis(ctx, inputs)
    summary = {
        "schema": SCHEMA,
        "method": ctx.method,
        "recipe": {
            "selector": recipe.selection.selector,
            "share": recipe.selection.share,
            "pilot_size": pilot_size_of(ctx),
            "construction": recipe.construction,
            "renderer": recipe.renderer,
            "bank_directory": recipe.bank_directory(ctx.config),
        },
        "pool": {
            "sd_pictures": inputs.pool_images,
            "renders": len(rows),
            "union": image_count,
            "render_share_of_captions": len(rows) / size,
            "renders_in_pairs": int(np.unique(pairs.image_row[pairs.origin == 1]).size),
            **selected.record,
        },
        "renders": renders,
        "front_end": front,
        "limits": {
            "min_score": pairing["summary"]["min_score"],
            "keep_count": pairing["summary"]["keep_count"],
        },
        "pairing": pairing["summary"],
        "other_pictures_rule": pairing["other_pictures_rule"],
        "invariants": pairing["invariants"],
        "gates": pairing_gates(ctx, pairing, pairs, rows, recipe.renderer),
        "render_gain": gain,
        "exposure": caption_exposure,
        "selection_analysis": analysis,
        "data_metrics": metrics,
    }
    write_json(ctx.output / "data_dictionary.json", PAIRING_DICTIONARY)
    write_json(ctx.output / "summary.json", summary)
    return summary
