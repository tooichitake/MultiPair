"""Macros of the selection of the renders and of what is measured about the arms after the fact: the
gain of the renders and its analysis and the audit."""

from __future__ import annotations

from .macro_kit import (
    F0,
    F1,
    F2,
    F3,
    PCT0,
    PCT1,
    PP0,
    PP1,
    derived,
    record,
    rows,
)
from .numbers import Macro
from .paper_layout import FULL, MAIN, PCMNET, SYNC

PRIORITY_GROUPS = (("Pilot", "pilot"), ("Rescue", "poor_match"), ("Long", "long_captions"))


def _selection() -> list[Macro]:
    where = {"profile": "coco", "arm": MAIN, "group": "all"}
    macros = [
        record("featuresCoco", F0, "selection", "features", **where),
        record("renderShareOurs", PCT0, "selection", "recipe_share", **where),
        record("rhoOurs", F1, "selection", "recipe_share", **where),
        record("rendersOursCoco", F0, "selection", "renders", **where),
        record("rendersAllCoco", F0, "selection", "renders", profile="coco", arm=FULL, group="all"),
        record("gainPositiveSelectedCoco", PCT1, "selection", "group_share_positive", **where),
        record("outOfPilotCaptionsCoco", F0, "selection", "out_of_pilot_captions", **where),
        record("outOfPilotRsquaredCoco", F2, "selection", "out_of_pilot_r2", **where),
    ]
    for label, group in PRIORITY_GROUPS:
        base = {"profile": "coco", "arm": MAIN, "group": group}
        macros += [
            record(f"tier{label}Captions", F0, "selection", "group_captions", **base),
            record(f"tier{label}MeanGain", F3, "selection", "group_mean_gain", **base),
        ]
    return macros


def _analysis() -> list[Macro]:
    macros = [
        record(
            "gainMeanSelectedCoco", F3, "gain_means", "mean_gain", profile="coco", set="selected"
        ),
        record(
            "gainMeanNotSelectedCoco",
            F3,
            "gain_means",
            "mean_gain",
            profile="coco",
            set="not_selected",
        ),
        record("meanGainCoco", F3, "orderings", "mean_gain", profile="coco", ordering="all"),
        record(
            "shareGainPositiveCoco",
            PCT1,
            "orderings",
            "share_positive",
            profile="coco",
            ordering="all",
        ),
    ]
    for label, ordering in (
        ("Repair", "repair"),
        ("RandomArm", "random_arm"),
        ("Predicted", "predicted"),
        ("RankSum", "rank_sum"),
        ("Oracle", "oracle"),
        ("Longest", "longest"),
        ("Groups", "priority_groups_random"),
        ("LowestFit", "lowest_sd_fit"),
    ):
        where = {"profile": "coco", "ordering": ordering}
        macros += [
            record(f"captured{label}", PP0, "orderings", "captured_pct", **where),
            record(f"captured{label}One", PP1, "orderings", "captured_pct", **where),
        ]
    for label, ordering in (
        ("Predicted", "predicted"),
        ("RankSum", "rank_sum"),
        ("LowestFit", "lowest_sd_fit"),
        ("Longest", "longest"),
    ):
        macros.append(
            record(
                f"spearman{label}",
                F2,
                "orderings",
                "spearman_out_of_pilot",
                profile="coco",
                ordering=ordering,
            )
        )
    return macros


def _audit() -> list[Macro]:
    macros = [
        record(f"judge{label}Coco", F1, "audit", "mean", profile="coco", arm=arm, stratum=stratum)
        for label, arm, stratum in (
            ("Orig", PCMNET, "sample"),
            ("Sync", SYNC, "sample"),
            ("Ours", MAIN, "sample"),
            ("OursRenderOwn", MAIN, "render_own"),
            ("OursRenderOther", MAIN, "render_other"),
        )
    ]
    macros += [
        derived("judgeSamplePairsMin", F0, "smallest_of", rows("audit", "pairs", stratum="sample")),
        derived("judgeSamplePairsMax", F0, "largest_of", rows("audit", "pairs", stratum="sample")),
        derived("judgeInvalidMax", F0, "largest_of", rows("audit", "invalid")),
    ]
    return macros


MACROS = [*_selection(), *_analysis(), *_audit()]
