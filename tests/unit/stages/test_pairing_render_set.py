"""The render set of an arm (``stages/pairing_render_set.py``): random, none, priority, the best
round trip and the summary record."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.context import RunContext, StageNotReadyError
from caption_curation.recipes import SelectionRecipe
from caption_curation.stages import pairing as pairing_stage
from caption_curation.stages import pairing_render_set, pairing_tables
from caption_curation.utils.integrity import IntegrityError, int64_sha256
from fakes.stage_inputs import (
    CAPTIONS,
    PRIORITY_KNOBS,
    TEXTS,
    best_with_poor_match_captions,
    context,
    finish,
    priority_set,
    priority_texts,
    rows_of,
    stage_02_best,
)


def test_a_random_selection_is_a_seeded_nested_prefix_of_one_permutation(tmp_path: Path) -> None:
    ctx = context(tmp_path, "repair_random", random_seed=3)
    small = rows_of(ctx, SelectionRecipe("random", 0.1))
    large = rows_of(ctx, SelectionRecipe("random", 0.2))
    assert len(small) == 20 and len(large) == 40 and len(set(large.tolist())) == 40
    assert large[:20].tolist() == small.tolist()
    again = context(tmp_path, "repair_random", random_seed=3)
    assert rows_of(again, SelectionRecipe("random", 0.1)).tolist() == (small.tolist())
    other = context(tmp_path, "repair_random", random_seed=4)
    assert rows_of(other, SelectionRecipe("random", 0.1)).tolist() != (small.tolist())
    # a random selection reads no stage 03: nothing under 03_selection exists
    assert not ctx.stage_directory("selection").exists()


def test_no_selection_renders_nothing(tmp_path: Path) -> None:
    ctx = context(tmp_path, "repair_no_render")
    assert len(rows_of(ctx, SelectionRecipe("none"))) == 0


def test_the_best_round_trip_is_stage_02s_own_product_and_must_cover_the_captions(
    tmp_path: Path,
) -> None:
    ctx = context(tmp_path, "repair")
    best = np.linspace(0.7, 0.99, CAPTIONS).astype(np.float32)
    stage_02_best(ctx, best)
    found = pairing_render_set.best_round_trip(ctx, CAPTIONS)
    assert found.dtype == np.float32 and np.array_equal(found, best)
    with pytest.raises(IntegrityError, match="do not cover"):
        pairing_render_set.best_round_trip(ctx, CAPTIONS + 1)


def test_a_priority_selection_is_the_pilot_the_poor_match_and_the_long_captions(
    priority: RunContext,
) -> None:
    recipe = SelectionRecipe("priority", 0.2)  # 40 renders
    rows = rows_of(priority, recipe)
    assert rows.dtype == np.int64 and len(rows) == 40 == len(set(rows.tolist()))
    # the pilot, ascending
    assert rows[:10].tolist() == list(range(0, 100, 10))
    # the poorly matched group: the first 6 of the 20 pool captions (190-194, 100-114) in the
    # learned order (199, 198, ...), long or not
    assert rows[10:16].tolist() == [194, 193, 192, 191, 190, 114]
    # then the long captions (rows 5k + 1) in the learned order, without 191 of the core
    expected = [row for row in range(199, 0, -1) if row % 5 == 1 and row != 191]
    assert len(expected) == 39 and expected[23] == 76
    assert rows[16:].tolist() == expected[:24]
    # at 50 % the class is every caption: the learned order fills the count after the core
    larger = rows_of(priority, SelectionRecipe("priority", 0.5))
    taken = {*range(0, 100, 10), 194, 193, 192, 191, 190, 114}
    rest = [row for row in range(199, -1, -1) if row not in taken]
    assert len(larger) == 100 and larger[:16].tolist() == rows[:16].tolist()
    assert larger[16:].tolist() == rest[:84]


def test_a_small_priority_set_is_the_pilot_and_a_prefix_of_the_poor_match(
    priority: RunContext,
) -> None:
    """The budget cuts the groups in priority order: the 7.5 % set (15 renders) is the pilot and the
    first 5 captions of the poorly matched group, and the set of a larger share starts with it."""
    knobs = {"poor_match_share": 0.10, "poor_match_pool_share": 0.20}  # a pool of 40, a core of 20
    ctx = context(priority.root, "repair", **knobs)
    small = rows_of(ctx, SelectionRecipe("priority", 0.075))
    large = rows_of(ctx, SelectionRecipe("priority", 0.15))
    assert len(small) == 15 and len(large) == 30
    assert small[:10].tolist() == list(range(0, 100, 10))  # the pilot, ascending
    assert large[:15].tolist() == small.tolist()
    core = large[10:30].tolist()  # the poorly matched group: 20 captions of the pool, learned order
    best = best_with_poor_match_captions()
    assert all(best[row] < 0.7 for row in core) and small[10:].tolist() == core[:5]


def test_the_full_share_renders_every_caption_in_the_priority_order(priority: RunContext) -> None:
    """At share 1.0 the long-caption class is every caption, so the set is all 200 captions: the
    pilot, the same poorly matched group as at 40 %, then the learned order of the rest."""
    full = priority_set(priority, SelectionRecipe("priority", 1.0))
    rows = full.rows
    assert sorted(rows.tolist()) == list(range(CAPTIONS))  # every caption, once
    record = full.record["priority"]
    assert (
        record["long_captions"] == CAPTIONS - 10 - 6 and record["long_class_captions"] == CAPTIONS
    )
    assert record["long_class_share_rendered"] == 1.0 and record["long_caption_min_words"] == 2
    main = rows_of(priority, SelectionRecipe("priority", 0.4))
    assert rows[:16].tolist() == main[:16].tolist()  # the pilot and the poorly matched group
    taken = set(rows[:16].tolist())
    assert rows[16:].tolist() == [row for row in range(199, -1, -1) if row not in taken]


def test_the_summary_records_what_a_priority_selection_is_made_of(priority: RunContext) -> None:
    record = priority_set(priority, SelectionRecipe("priority", 0.2)).record
    assert record == {
        "priority": {
            "pilot": 10,
            "poor_match": 6,
            "long_captions": 24,
            "order_sha256": int64_sha256(np.arange(CAPTIONS)[::-1].copy()),
            "long_caption_min_words": 7,
            "long_class_captions": 40,
            "long_class_rendered": 25,  # 191 of the core and the 24 of the group
            "long_class_share_rendered": 0.625,
            "poor_match_pool_captions": 20,
            "poor_match_pool_rendered": 9,  # the core of 6 and 111, 106, 101 of the long group
            "poor_match_pool_max_score": pytest.approx(0.664, abs=1e-6),
            "poor_match_share": 0.03,
            "poor_match_count": 6,
            "poor_match_pool_share": 0.10,
        }
    }
    filled = priority_set(priority, SelectionRecipe("priority", 0.5)).record
    assert filled["priority"]["long_caption_min_words"] == 2  # the class is every caption
    assert filled["priority"]["long_class_captions"] == 200
    assert filled["priority"]["long_captions"] == 84
    # the other selectors add no field to the summary's pool record
    for other in (SelectionRecipe("random", 0.1), SelectionRecipe("none")):
        assert pairing_render_set.render_set(priority, other, TEXTS).record == {}
    # the notebook's pool table shows the record row by row; another arm's table has no such row
    pool = {"sd_pictures": 200, "renders": 40, "renders_in_pairs": 30}
    table = pairing_tables.pool_table({"pool": {**pool, **record}, "invariants": {"a": True}})
    assert table["priority: poor_match"] == "6" and table["priority: long_captions"] == "24"
    assert table["priority: long_class_share_rendered"] == "0.625"
    plain = pairing_tables.pool_table({"pool": pool, "invariants": {"a": True}})
    assert not [name for name in plain.index if name.startswith("priority")]


def test_the_settings_of_a_priority_selection_move_its_set(priority: RunContext) -> None:
    recipe = SelectionRecipe("priority", 0.2)
    base = rows_of(priority, recipe).tolist()
    changes = (
        {"poor_match_share": 0.0},  # no core: the pilot and 30 long captions
        {"poor_match_pool_share": 0.025},  # only 190-194 are in the pool: the core holds 5 captions
    )
    found = {}
    for change in changes:
        ctx = context(priority.root, "repair", **{**PRIORITY_KNOBS, **change})
        rows = rows_of(ctx, recipe).tolist()
        assert len(rows) == 40 == len(set(rows)) and rows[:10] == base[:10] and rows != base
        found[next(iter(change))] = rows
    assert 114 not in found["poor_match_share"] and 192 not in found["poor_match_share"]
    assert found["poor_match_pool_share"][10:15] == [194, 193, 192, 191, 190]
    assert found["poor_match_pool_share"][15] == 196


def test_a_priority_selection_reads_stages_01_to_03_and_refuses_another_pilot(
    priority: RunContext, tmp_path: Path
) -> None:
    with pytest.raises(IntegrityError, match="drew"):
        rows_of(
            context(priority.root, "repair", **{**PRIORITY_KNOBS, "pilot_size": 11}),
            SelectionRecipe("priority", 0.2),
        )
    with pytest.raises(IntegrityError, match="pilot"):  # 4 % are 8 renders: the pilot of 10
        rows_of(priority, SelectionRecipe("priority", 0.04))
    # the captions of another source are refused
    with pytest.raises(IntegrityError, match="does not cover"):
        rows_of(priority, SelectionRecipe("priority", 0.2), priority_texts()[:-1])
    # the stage needs stage 02 (the poorly matched pool) and stage 03 (the pilot and the ranking)
    ctx = context(tmp_path / "fresh", "repair")
    with pytest.raises(StageNotReadyError, match="features_assignment"):
        pairing_stage.require_inputs(ctx)
    stage_02_best(ctx, best_with_poor_match_captions())
    with pytest.raises(StageNotReadyError, match="selection"):
        pairing_stage.require_inputs(ctx)
    finish(ctx, "selection")
    assert pairing_stage.require_inputs(ctx).selection.selector == "priority"
