"""Stage 03 glue: the pilot limit, gate R and the pilot check of ``preflight``."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.stages import layout
from caption_curation.stages import selection as selection_stage
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import write_jsonl
from fakes.stage_inputs import CAPTIONS, captions_table, finish


def selection_context(
    tmp_path: Path, methods: tuple[str, ...] = ("sync",), **selection
) -> RunContext:
    base = Config()
    return RunContext(
        tmp_path,
        dataclasses.replace(
            base,
            selection=dataclasses.replace(base.selection, **{"pilot_size": 10, **selection}),
            training=dataclasses.replace(base.training, methods=methods),
        ),
        "selection",
    )


def test_the_pilot_must_fit_the_smallest_share_among_the_trained_arms_that_read_the_ranking() -> (
    None
):
    def limit(methods: tuple[str, ...], captions: int = CAPTIONS) -> int:
        training = dataclasses.replace(Config().training, methods=methods)
        return selection_stage.pilot_limit(
            dataclasses.replace(Config(), training=training), captions
        )

    assert limit(("sync", "pcmnet")) == CAPTIONS  # no arm reads the ranking: only the corpus
    assert limit(("sync", "repair")) == 80  # 40 %
    assert limit(("repair", "repair_all", "repair_random")) == 80  # 40 %
    assert limit(("repair", "repair_all"), 1_000) == 400
    assert limit(("repair_all",)) == CAPTIONS  # every caption is rendered
    assert limit(("repair_random", "repair_no_render")) == CAPTIONS  # no pilot


def test_gate_r_counts_the_pilots_failed_slots_and_hashed_pictures() -> None:
    report = {"covered": 10, "drawn": 0, "failed": [], "verified_pictures": 10}
    gate = selection_stage.render_gate(report, 10)
    assert gate == {
        "computed": True,
        "pilot_renders": 10,
        "covered_before": 10,
        "drawn": 0,
        "failed_slots": 0,
        "verified_pictures": 10,
    }
    assert not selection_stage.render_gate(None, 10)["computed"]


def test_a_pilot_that_does_not_fit_the_share_stops_before_a_receipt_exists(tmp_path: Path) -> None:
    """200 captions at the smallest share the profile trains, 40 %, are 80 renders; a pilot of 81
    does not fit (the render count of a share is floored, never raised to the pilot)."""
    ctx = selection_context(tmp_path, methods=("sync", "repair_all", "repair"), pilot_size=81)
    prepare = finish(ctx, "prepare")
    finish(ctx, "features_assignment")
    table = captions_table()
    write_jsonl(
        prepare / layout.TABLES / "captions.jsonl",
        [
            {"caption_id": cid, "text": text, "split": "train", "image_id": f"i{row}"}
            for row, (cid, text) in enumerate(zip(table.ids, table.texts, strict=True))
        ],
    )
    write_jsonl(
        prepare / layout.TABLES / "images.jsonl",
        [
            {"image_id": f"i{i}", "path": f"p{i}", "sha256": f"s{i}", "caption_row": i}
            for i in range(CAPTIONS)
        ],
    )
    with pytest.raises(
        IntegrityError, match=r"pilot \(81 captions\) is larger than the 80 renders"
    ):
        selection_stage.preflight(ctx)
    assert not (ctx.output / "receipt.json").exists()
