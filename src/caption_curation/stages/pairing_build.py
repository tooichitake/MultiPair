"""The pairing stage's pairs: the construction over the arm's candidate graph, its invariants and
the files of the build (the first flow's pairs, the weight search, ``pairing.json``,
``pairs.npz``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..assignment.weight_record import plot_arguments, select_weight
from ..context import RunContext
from ..data.pairs import ROLE_OTHER, ROLE_OWN
from ..pairing.construction import PASSES_WITHOUT_OWN_PAIR
from ..pairing.invariants import require_invariants
from ..pairing.multi_image import build_pairs
from ..pairing.passes import own_mask
from ..pairing.result import PairingResult
from ..recipes import PairingRecipe
from ..utils.io import read_json, write_json
from ..viz.curation import plot_weight_tradeoff
from . import layout
from .pairing_inputs import Inputs


def text_groups(texts: list[str]) -> np.ndarray:
    """The id of every caption's exact text (captions with the same text share it)."""
    ids: dict[str, int] = {}
    return np.fromiter(
        (ids.setdefault(text, len(ids)) for text in texts), dtype=np.int64, count=len(texts)
    )


def build(
    ctx: RunContext,
    recipe: PairingRecipe,
    inputs: Inputs,
    rows: np.ndarray,
    candidates: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """The pairs, their invariants and the counts. ``pairs.npz`` is written last (a finished arm
    for the training stage); a restart that finds it reads the record back."""
    done = ctx.output / "pairs.npz"
    record = ctx.output / "pairing.json"
    if done.is_file() and record.is_file():
        return read_json(record)
    size = len(inputs.captions)
    drawn_for = np.concatenate([np.arange(size, dtype=np.int64), rows])
    own = own_mask(candidates, drawn_for, text_groups(inputs.captions.texts))
    tradeoff = ctx.output / layout.TRADEOFF
    with ctx.operation("build_pairs", construction=recipe.construction, renders=len(rows)):
        result = build_pairs(
            candidates,
            scores,
            own,
            drawn_for,
            inputs.pool_images,
            construction=recipe.construction,
            min_score=inputs.min_score,
            keep_count=inputs.keep_count,
            other_pictures=recipe.other_pictures,
            tradeoff=tradeoff,
        )
    checks = require_invariants(
        result.pairs,
        candidates=candidates,
        score=scores,
        own=own,
        min_score=result.min_score,
        cut_score=result.cut_score,
        kept_rows=result.kept_rows,
        construction=result.construction,
        image_count=len(drawn_for),
        pool_images=inputs.pool_images,
        first_pairs=result.first_pairs,
        other_pictures=result.other_pictures,
        collapsed_from=result.collapsed_from,
    )
    save_pairs_sets(ctx, result, tradeoff)
    payload = {
        "summary": result.summary.to_record(),
        "invariants": checks,
        "other_pictures_rule": other_pictures_rule_record(result),
    }
    write_json(record, payload)
    result.pairs.validate(size, len(drawn_for), repeated=recipe.repeats_pairs)
    result.pairs.save(done)  # last
    return payload


def save_pairs_sets(ctx: RunContext, result: PairingResult, tradeoff: Path) -> None:
    """The sets the pairs came from (the first flow's pairs, the kept ones) and, when the weight
    was searched, the search's selection record and figure."""
    result.first_pairs.save(ctx.output / layout.FIRST_PASS / "pairs.npz")
    result.kept_pairs.save(ctx.output / layout.FIRST_PASS / "kept.npz")
    if result.points:
        select_weight(result.points, tradeoff)
        plot_weight_tradeoff(**plot_arguments(result.points), path=tradeoff / "tradeoff.png")


def other_pictures_rule_record(result: PairingResult) -> dict | None:
    """The rule of the other pictures and what it did (``pairing.json`` ``other_pictures_rule``),
    or ``None`` for the argmax construction (its pairs have no roles). Every kept caption has up to
    ``other_pictures`` pictures of other captions (the recipe's count), one flow each, but a kept
    caption without an own pair takes part in the first ``PASSES_WITHOUT_OWN_PAIR`` flows only.
    The counts: the kept captions with and without an own pair and how many of the former got a
    second and a third other picture. They are counts of distinct pictures: for ``one_image`` they
    describe the pairs before the collapse."""
    if result.pairs.role is None:  # the argmax construction has no roles
        return None
    pairs = result.pairs if result.collapsed_from is None else result.collapsed_from
    kept = result.kept_rows
    size = int(max(kept.max(), pairs.caption_row.max())) + 1
    owners = np.bincount(pairs.caption_row[pairs.role == ROLE_OWN], minlength=size) > 0
    others = np.bincount(pairs.caption_row[pairs.role == ROLE_OTHER], minlength=size)
    with_own = owners[kept]
    return {
        "rule": "a kept caption takes the flows of the other pictures after the first only "
        "with an own pair",
        "other_pictures_per_caption": result.other_pictures,
        "passes_without_an_own_pair": PASSES_WITHOUT_OWN_PAIR,
        "kept_captions": len(kept),
        "kept_captions_with_an_own_pair": int(with_own.sum()),
        "kept_captions_without_an_own_pair": int((~with_own).sum()),
        "with_an_own_pair_with_two_other_pictures": int(((others[kept] >= 2) & with_own).sum()),
        "with_an_own_pair_with_three_other_pictures": int(((others[kept] >= 3) & with_own).sum()),
        "pairs": len(pairs),
    }
