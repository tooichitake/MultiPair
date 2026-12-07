"""Inputs shared by the tests of stages 03 and 04: contexts, finished stages and priority texts."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.data.tables import CaptionTable
from caption_curation.recipes import SelectionRecipe
from caption_curation.stages import layout, pairing_inputs, pairing_render_set
from caption_curation.utils.integrity import ordered_strings_sha256
from caption_curation.utils.io import save_npz, write_json, write_jsonl

CAPTIONS = 200


def config(**selection) -> Config:
    base = Config()
    return dataclasses.replace(
        base, selection=dataclasses.replace(base.selection, **{"pilot_size": 10, **selection})
    )


def context(root: Path, method: str | None, stage: str = "pairing", **selection) -> RunContext:
    return RunContext(root, config(**selection), stage, method)


TEXTS = [f"text {row}" for row in range(CAPTIONS)]


def rows_of(ctx: RunContext, recipe: SelectionRecipe, texts: list[str] | None = None) -> np.ndarray:
    """The caption rows of the render set of ``recipe`` (``texts``: the captions of the source,
    by default those the selector needs)."""
    if texts is None:
        texts = priority_texts() if recipe.selector == "priority" else TEXTS
    return pairing_render_set.render_set(ctx, recipe, texts).rows


def priority_set(ctx: RunContext, recipe: SelectionRecipe) -> pairing_render_set.RenderSet:
    return pairing_render_set.render_set(ctx, recipe, priority_texts())


def finish(ctx: RunContext, stage: str, method: str | None = None) -> Path:
    directory = ctx.stage_directory(stage, method)
    write_json(directory / "receipt.json", {"status": "complete"})
    return directory


def captions_table() -> CaptionTable:
    return CaptionTable([f"c{i}" for i in range(CAPTIONS)], [f"text {i}" for i in range(CAPTIONS)])


MIN_SCORE = 0.75390625  # COCO's: the lowest round-trip score sync keeps


def inputs(pool: str = "pool") -> pairing_inputs.Inputs:
    """The inputs of an arm over the 200 captions: SynC's lowest kept score is 0.8 and its count
    floor(0.9 * 200)."""
    table = captions_table()
    return pairing_inputs.Inputs(
        table, ordered_strings_sha256(table.texts), pool, CAPTIONS, Path("stage02"), 0.8, 180
    )


def stage_02_best(ctx: RunContext, best: np.ndarray) -> Path:
    """A finished stage 02 that holds the best round-trip score of every caption."""
    directory = finish(ctx, "features_assignment")
    save_npz(directory / layout.CAPTION_BEST, best_score=best.astype(np.float32))
    return directory


PRIORITY_KNOBS = {"poor_match_share": 0.03, "poor_match_pool_share": 0.10}


def best_with_poor_match_captions() -> np.ndarray:
    """Best SD round-trip scores of 200 captions: rows 190-194 (also top-ranked by the learned
    selector of the ``ranked`` fixture) and 100-114 are the poorest served, in that order."""
    best = np.full(CAPTIONS, 0.90, dtype=np.float32)
    best[190:195] = 0.60 + 0.001 * np.arange(5)
    best[100:115] = 0.65 + 0.001 * np.arange(15)
    return best


def priority_texts() -> list[str]:
    """Caption texts of the 200 captions: every fifth row from 1 (1, 6, ...) has seven words, the
    others two. At a share of 20 % the long class is the 40 seven-word captions; at 50 % the
    largest word count that keeps half of the captions is 2: every caption is in the class."""
    return [f"{row} a dog sits on a couch" if row % 5 == 1 else f"text {row}" for row in range(200)]


def stage_01_captions(ctx: RunContext, texts: list[str]) -> None:
    """A finished prepare stage whose caption table holds ``texts``."""
    write_jsonl(
        finish(ctx, "prepare") / layout.TABLES / "captions.jsonl",
        [{"caption_id": f"c{row}", "text": text} for row, text in enumerate(texts)],
    )
