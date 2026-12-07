"""The audit summary reads the parsed judge ratings and compares the arm with its control."""

from __future__ import annotations

import numpy as np

from caption_curation.audit import panel
from caption_curation.audit import summary as audit_summary
from caption_curation.audit.summary import judged_item_scores
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN
from caption_curation.stages import audit_tables as tables


def rated(overall, groups=None):
    return {
        "parsed": {
            "status": "rated",
            "rating": {"overall": overall},
            "reward": overall / 100,
            "facets": groups or {},
        }
    }


def item(method, row, image, *, role=0, strata=("sample",), render=False):
    return panel.PanelItem(
        key=f"{method}:{row}:{image}",
        method=method,
        caption_row=row,
        caption=f"c{row}",
        image_path=f"p/{image}.jpg",
        image_id=f"id{image}",
        is_render=render,
        role=role,
        strata=tuple(strata),
        pair_key=panel.pair_key(row, f"id{image}"),
    )


def test_the_judged_groups_are_the_alignment_checklist_groups():
    from caption_curation.config import AuditConfig

    assert audit_summary.judge_groups(AuditConfig().judge_options) == (
        "Attributes",
        "Actions",
        "Layout",
        "Relations",
        "Scene",
    )


def test_judged_scores_use_rating_overall_reward_and_groups():
    one = rated(
        80.0, {"Color": 100.0, "Quantity": 100.0, "Real-world Scene": 60.0}
    )  # facet names map to groups
    two = rated(60.0, {"Attributes": 60.0, "Material_Properties": 100.0, "Scene": None})
    scores = [
        judged_item_scores(one["parsed"], "Alignment"),
        judged_item_scores(two["parsed"], "Alignment"),
    ]
    assert scores[0]["overall"] == 80.0 and scores[0]["reward"] == 0.8
    assert scores[0]["groups"] == {"Attributes": 100.0, "Scene": 60.0}
    assert scores[1]["groups"] == {"Attributes": 80.0}  # Scene not applicable: left out
    assert judged_item_scores({"status": "invalid_response", "rating": None}, "Alignment") is None


def test_the_interval_is_over_captions_and_a_caption_counts_once():
    # caption 1 has two rated pairs (40 and 60), caption 2 one (80): the means are 50 and 80
    items = [item("arm", 1, 1), item("arm", 1, 2, role=ROLE_OTHER), item("arm", 2, 3)]
    records = {
        items[0].pair_key: rated(40.0),
        items[1].pair_key: rated(60.0),
        items[2].pair_key: rated(80.0),
    }
    result = audit_summary.judge_summary(items, records, options={}, seed=1, arm="arm")
    sample = result["methods"]["arm"]
    assert sample["pairs"] == 3 and sample["rated"] == 3 and sample["captions"] == 2
    assert sample["overall"]["mean"] == 65.0  # not the pair mean 60.0
    assert result["panel_captions"] == 2 and result["distinct_pairs"] == 3


def test_invalid_and_missing_verdicts_stay_unrated():
    items = [item("arm", 1, 1), item("arm", 2, 2), item("arm", 3, 3)]
    records = {
        items[0].pair_key: rated(70.0),
        items[1].pair_key: {"parsed": {"status": "invalid_response", "rating": None}},
    }  # the third pair was never judged
    result = audit_summary.judge_summary(items, records, options={}, seed=1, arm="arm")
    arm = result["methods"]["arm"]
    assert (arm["pairs"], arm["rated"], arm["invalid"], arm["captions"]) == (3, 1, 2, 1)


def test_the_arm_is_paired_with_the_control_on_the_same_captions_and_other_with_own():
    items = [
        item("arm", 1, 1, role=ROLE_OWN, strata=("sample", "own", "render"), render=True),
        item("arm", 1, 9, role=ROLE_OTHER, strata=("sample", "other")),
        item("arm", 2, 2, role=ROLE_OWN, strata=("sample", "own")),
        item("arm", 2, 8, role=ROLE_OTHER, strata=("sample", "other")),
        item("sync", 1, 5, strata=("sample", "own", "other", "render")),
        item("sync", 2, 2, strata=("sample", "own", "other")),
        item("sync", 3, 3, strata=("sample",)),  # a control pair of a caption the arm lacks
    ]
    values = {
        "arm:1:1": 70.0,  # a render of caption 1
        "arm:1:9": 55.0,
        "arm:2:2": 60.0,
        "arm:2:8": 50.0,
        "sync:1:5": 60.0,
        "sync:2:2": 60.0,
        "sync:3:3": 99.0,
    }
    records = {i.pair_key: rated(values[i.key]) for i in items}
    result = audit_summary.judge_summary(
        items, records, options={}, seed=1, arm="arm", control="sync"
    )
    paired = result["paired"]
    assert set(paired) == {"sample", "own", "other", "render", "other_vs_own"}
    # sample: caption 1 arm mean 62.5 against 60, caption 2 55 against 60 (caption 3 is unpaired)
    sample = paired["sample"]["measures"]["overall"]
    assert sample["n"] == 2 and sample["difference"] == np.mean([2.5, -5.0])
    assert (paired["sample"]["before"], paired["sample"]["after"]) == ("sync", "arm")
    assert paired["render"]["measures"]["overall"]["n"] < 2  # one caption: only the count
    assert paired["own"]["measures"]["overall"]["difference"] == np.mean([10.0, 0.0])
    # inside the arm: other minus own on captions 1 and 2
    cost = paired["other_vs_own"]["measures"]["overall"]
    assert (paired["other_vs_own"]["before"], paired["other_vs_own"]["after"]) == ("own", "other")
    assert cost["difference"] == np.mean([55.0 - 70.0, 50.0 - 60.0])
    # the sample stratum lists the control's three pairs next to the arm's four
    assert result["strata"]["sample"]["sync"]["pairs"] == 3
    assert result["strata"]["render"]["arm"]["render_pairs"] == 1


def test_the_control_has_no_paired_block_against_itself():
    items = [item("sync", 1, 1), item("sync", 2, 2)]
    records = {i.pair_key: rated(50.0) for i in items}
    result = audit_summary.judge_summary(items, records, options={}, seed=1, arm="sync")
    assert result["paired"] == {} and result["control"] is None


def test_paired_difference_matches_by_caption_row_and_needs_two_pairs():
    before = {1: 50.0, 2: 60.0, 3: 70.0, 9: 1.0}
    after = {1: 60.0, 2: 70.0, 3: 80.0, 8: 99.0}
    result = audit_summary.paired_difference(before, after, seed=1)
    assert result["n"] == 3 and result["difference"] == 10.0
    assert result["ci_low"] == result["ci_high"] == 10.0  # a constant shift
    assert audit_summary.paired_difference({1: 1.0}, {1: 2.0}, seed=1) == {"n": 1}


def test_the_notebook_tables_show_intervals_group_counts_and_paired_rows():
    interval = {"mean": 66.2, "ci_low": 61.9, "ci_high": 70.8}
    judge = {
        "strata": {
            "sample": {
                "repair": {
                    "pairs": 100,
                    "rated": 99,
                    "invalid": 1,
                    "captions": 70,
                    "render_pairs": 5,
                    "overall": interval,
                    "groups": {"Attributes": {"rated": 40, **interval}},
                }
            }
        },
        "paired": {
            "render": {
                "before": "sync",
                "after": "repair",
                "measures": {
                    "overall": {
                        "n": 30,
                        "before_mean": 60.0,
                        "after_mean": 66.0,
                        "difference": 6.0,
                        "ci_low": 1.0,
                        "ci_high": 11.0,
                        "p_value": 0.02,
                    },
                    "group:Scene": {"n": 1},
                },
            }
        },
    }
    table = tables.judge_table(judge)
    assert table.loc[("sample", "MultiPair"), "overall"] == "66.2 [61.9, 70.8]"
    assert table.loc[("sample", "MultiPair"), "renders"] == 5
    groups = tables.judge_group_table(judge, ["Attributes", "Scene"])
    assert groups.loc[("sample", "MultiPair"), "Attributes"] == "66.2 (40)"
    assert groups.loc[("sample", "MultiPair"), "Scene"] == "-"
    paired = tables.paired_table(judge)
    row = paired.loc[("render", "MultiPair - SynC", "overall")]
    assert row["difference [95% CI]"] == "+6.0 [+1.0, +11.0]"
    assert paired.loc[("render", "MultiPair - SynC", "group:Scene"), "captions"] == 1
    scalars, strata = tables.human_tables(
        {
            "exported": 8,
            "items": 12,
            "methods": ["a"],
            "strata": {"sample": 12},
            "strata_pairs": {"sample": 8},
        }
    )
    assert scalars["exported"] == 8 and strata.loc["sample", "distinct pairs"] == 8


def test_the_arm_is_compared_with_the_pairs_of_another_arm_over_the_captions_both_rate():
    """The control's pair and another arm's pair of the same captions, each its own entry."""
    arm = [item("arm", 1, 1), item("arm", 2, 2), item("arm", 3, 3)]
    control = [item("sync", 1, 1), item("sync", 2, 2), item("sync", 3, 3)]
    other = [item("pcmnet", 1, 9), item("pcmnet", 2, 8), item("pcmnet", 5, 7)]
    ratings = {1: 80.0, 2: 70.0, 3: 60.0}
    records = {}
    for row, value in ratings.items():
        records[panel.pair_key(row, f"id{row}")] = rated(value)  # the arm's and the control's pair
    records[panel.pair_key(1, "id9")] = rated(50.0)
    records[panel.pair_key(2, "id8")] = rated(60.0)  # the other arm's caption 5 was never rated
    result = audit_summary.judge_summary(
        [*arm, *control], records, options={}, seed=1, arm="arm", control="sync", compared=other
    )
    assert set(result["paired"]) == {"sample", "sample:pcmnet"}
    against = result["paired"]["sample:pcmnet"]
    assert (against["before"], against["after"]) == ("pcmnet", "arm")
    overall = against["measures"]["overall"]
    assert overall["n"] == 2  # captions 1 and 2: the ones both have a rating for
    assert overall["before_mean"] == 55.0 and overall["after_mean"] == 75.0
    assert overall["difference"] == 20.0
    assert result["paired"]["sample"]["measures"]["overall"]["difference"] == 0.0
    # the other arm's items enter no count of this panel
    assert set(result["methods"]) == {"arm", "sync"} and result["items"] == 6
    assert result["distinct_pairs"] == 3


def test_an_arm_without_compared_items_has_the_paired_entries_it_always_had():
    items = [item("arm", 1, 1), item("sync", 1, 1)]
    records = {panel.pair_key(1, "id1"): rated(70.0)}
    plain = audit_summary.judge_summary(
        items, records, options={}, seed=1, arm="arm", control="sync"
    )
    assert set(plain["paired"]) == {"sample"}
