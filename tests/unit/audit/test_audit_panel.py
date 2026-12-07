"""The audit panel: strata of (caption, picture) pairs, the control's pairs of the same captions."""

from __future__ import annotations

import numpy as np

from caption_curation.audit import panel
from caption_curation.data.pairs import RENDER, ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.data.tables import CaptionTable, ImageTable
from fakes.audit_project import NUM_CAPTIONS, RENDERED, arm_pairs, sync_pairs
from fakes.pairs import make_pairs


def strata_of(pairs, control, **kwargs):
    options = {"sample_pairs": 8, "render_pairs": 3, "seed": 3, "num_captions": NUM_CAPTIONS}
    return panel.panel_strata(pairs, control, **{**options, **kwargs})


def pictures():
    count = NUM_CAPTIONS
    pool = ImageTable(
        [f"i{i}" for i in range(count)],
        [f"pool/{i}.jpg" for i in range(count)],
        [f"s{i}" for i in range(count)],
        np.arange(count),
    )
    return panel.picture_index(
        pool, [f"bank/{row}.jpg" for row in RENDERED], [f"r{row}" for row in RENDERED]
    )


def items_of(pairs, control, strata):
    captions = CaptionTable([f"c{i}" for i in range(NUM_CAPTIONS)], [f"t{i}" for i in range(12)])
    return panel.panel_items("arm", "sync", pairs, control, strata, captions, pictures())


def test_first_captions_are_whole_captions_from_the_front_of_the_order():
    order = np.array([4, 2, 0, 3, 1])
    counts = np.array([2, 1, 2, 0, 1])  # pairs per caption; caption 3 has none
    assert panel.first_captions(order, counts, 3).tolist() == [
        4,
        2,
    ]  # caption 4 (1 pair) and 2 (2) fill 3; 0 would not fit
    assert panel.first_captions(order, counts, 2).tolist() == [4]
    assert panel.first_captions(order, counts, 100).tolist() == [4, 2, 0, 1]  # none for caption 3
    assert panel.first_captions(order, counts, 0).tolist() == []


def test_the_order_is_one_seeded_permutation_of_all_captions():
    first = panel.caption_order(7, 50)
    assert sorted(first.tolist()) == list(range(50))
    assert first.tolist() == panel.caption_order(7, 50).tolist()
    assert first.tolist() != panel.caption_order(8, 50).tolist()


def test_the_strata_are_the_sample_its_role_views_and_the_render_pairs():
    pairs, control = arm_pairs(), sync_pairs()
    strata = strata_of(pairs, control)
    assert list(strata) == [
        panel.SAMPLE,
        panel.OWN,
        panel.OTHER,
        panel.RENDER_STRATUM,
        panel.RENDER_OWN,  # the fake's renders are all the caption's own: no render_other
    ]
    sample, own, other = strata[panel.SAMPLE], strata[panel.OWN], strata[panel.OTHER]
    assert len(sample.arm_positions) <= 8  # whole captions that fit into the size
    assert set(own.arm_positions) | set(other.arm_positions) == set(sample.arm_positions)
    assert not set(own.arm_positions) & set(other.arm_positions)
    assert (pairs.role[own.arm_positions] == ROLE_OWN).all()
    assert (pairs.role[other.arm_positions] == ROLE_OTHER).all()


def test_the_render_stratum_holds_only_renders_and_the_sample_may_hold_other_pictures():
    pairs, control = arm_pairs(), sync_pairs()
    strata = strata_of(pairs, control)
    render = strata[panel.RENDER_STRATUM]
    assert len(render.arm_positions) == 3
    assert (pairs.origin[render.arm_positions] == RENDER).all()
    assert set(pairs.caption_row[render.arm_positions]) <= set(RENDERED)
    items = items_of(pairs, control, strata)
    in_render = [item for item in items if panel.RENDER_STRATUM in item.strata]
    assert [item.is_render for item in in_render if item.method == "arm"] == [True] * 3
    assert not any(item.is_render for item in in_render if item.method == "sync")
    assert any(not item.is_render for item in items if panel.SAMPLE in item.strata)


def render_pairs_with_other_role() -> Pairs:
    """The fake arm's pairs where the other pictures of captions 0 and 2 are renders."""
    pairs = arm_pairs()
    other = np.flatnonzero(pairs.role == ROLE_OTHER)[:2]
    images = pairs.image_row.copy()
    images[other] = [NUM_CAPTIONS, NUM_CAPTIONS + 1]
    origin = pairs.origin.copy()
    origin[other] = RENDER
    return make_pairs(
        pairs.caption_row.tolist(), images.tolist(), origin.tolist(), pairs.role.tolist()
    )


def test_the_render_stratum_has_a_view_for_own_renders_and_one_for_other_captions_renders():
    pairs, control = render_pairs_with_other_role(), sync_pairs()
    strata = strata_of(pairs, control, render_pairs=20)
    render = strata[panel.RENDER_STRATUM].arm_positions
    own, other = strata[panel.RENDER_OWN], strata[panel.RENDER_OTHER]
    assert set(own.arm_positions) | set(other.arm_positions) == set(render)
    assert not set(own.arm_positions) & set(other.arm_positions)
    assert (pairs.role[own.arm_positions] == ROLE_OWN).all()
    assert (pairs.role[other.arm_positions] == ROLE_OTHER).all()
    assert len(own.arm_positions) == 4 and len(other.arm_positions) == 2
    # the control's pairs of each view's captions come with it, as for own and other
    for selection in (own, other):
        rows = set(pairs.caption_row[selection.arm_positions].tolist())
        assert set(control.caption_row[selection.control_positions].tolist()) == rows - {9}
    # no pair is added: the distinct pairs of the items equal those of the old strata
    old = {key: strata[key] for key in (panel.SAMPLE, panel.OWN, panel.OTHER, panel.RENDER_STRATUM)}
    keys = lambda found: {  # noqa: E731
        entry.key for entry in panel.distinct_pairs(items_of(pairs, control, found))
    }
    assert keys(old) == keys(strata)


def test_the_control_pairs_belong_to_the_captions_of_the_stratum():
    pairs, control = arm_pairs(), sync_pairs()
    strata = strata_of(pairs, control)
    for name, selection in strata.items():
        arm_rows = set(pairs.caption_row[selection.arm_positions].tolist())
        control_rows = control.caption_row[selection.control_positions]
        assert set(control_rows.tolist()) <= arm_rows, name
        # every control pair of those captions is there (SynC drops caption 9 only)
        assert set(control_rows.tolist()) == arm_rows - {9}, name
        assert arm_rows == set(selection.caption_rows.tolist())
    items = items_of(pairs, control, strata)
    assert {item.method for item in items} == {"arm", "sync"}
    assert all(item.role == 0 for item in items if item.method == "sync")


def test_the_control_itself_has_no_control_block_and_no_role_strata():
    control = sync_pairs()
    strata = strata_of(control, None)
    assert list(strata) == [panel.SAMPLE]  # no role column and no render
    assert panel.RENDER_OWN not in strata and panel.RENDER_OTHER not in strata
    assert strata[panel.SAMPLE].control_positions.size == 0


def test_the_panel_depends_on_the_arm_the_control_and_the_seed_alone():
    pairs, control = arm_pairs(), sync_pairs()
    first = strata_of(pairs, control)
    again = strata_of(pairs.subset(np.arange(len(pairs))), control.subset(np.arange(len(control))))
    for name in first:
        assert first[name].arm_positions.tolist() == again[name].arm_positions.tolist()
    other_seed = strata_of(pairs, control, seed=4)
    assert (
        other_seed[panel.SAMPLE].caption_rows.tolist() != first[panel.SAMPLE].caption_rows.tolist()
    )


def test_arms_share_the_captions_both_pair_in_the_order_and_a_smaller_panel_is_a_prefix():
    count = 400
    rows = np.arange(count)
    full = Pairs(
        rows.astype(np.int32),
        rows.astype(np.int64),
        np.zeros(count, np.int16),
        np.zeros(count, np.float32),
        np.zeros(count, np.int8),
    )
    kept = full.subset(rows % 10 != 0)  # an arm that dropped every tenth caption
    options = {"render_pairs": 0, "seed": 5, "num_captions": count}
    big = panel.panel_strata(full, None, sample_pairs=60, **options)[panel.SAMPLE]
    small = panel.panel_strata(full, None, sample_pairs=20, **options)[panel.SAMPLE]
    other = panel.panel_strata(kept, None, sample_pairs=60, **options)[panel.SAMPLE]
    assert set(small.caption_rows) < set(big.caption_rows) and len(small.caption_rows) == 20
    assert not any(row % 10 == 0 for row in other.caption_rows)
    assert len(set(big.caption_rows) & set(other.caption_rows)) >= 50  # nearly all shared


def test_an_item_lists_every_stratum_that_holds_it_and_pairs_are_distinct():
    pairs, control = arm_pairs(), sync_pairs()
    items = items_of(pairs, control, strata_of(pairs, control))
    assert len({item.key for item in items}) == len(items)
    both = [item for item in items if {panel.SAMPLE, panel.OWN} <= set(item.strata)]
    assert both and all(item.role == ROLE_OWN for item in both if item.method == "arm")
    entries = panel.distinct_pairs(items)
    # the arm's own SD pair of a caption is SynC's pair of it: one entry, two methods
    shared = [entry for entry in entries if len(entry.methods) == 2]
    assert shared and all(entry.roles == {"sync": 0, "arm": ROLE_OWN} for entry in shared)
    assert len(entries) < len(items)
    assert panel.pair_key(3, "a") == panel.pair_key(3, "a") != panel.pair_key(3, "b")
    item = items[0]
    assert panel.rating_of({item.pair_key: "pair", item.key: "own"}, item) == "pair"
    assert panel.rating_of({}, item) is None
