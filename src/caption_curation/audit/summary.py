"""Summaries of the audit ratings of one panel: Q-Judger scores per stratum and method with
bootstrap intervals over captions, and the paired differences against the control, against the arms
audited before it and between the arm's own and other pictures.

Pure functions of the panel items and the stored records; the engines that produce the records
are bound in ``stages.audit``. A caption is the resampling unit: a caption with two rated pairs
in a stratum counts once, with the mean of its pairs, so the interval does not treat the two
pictures of one caption as independent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from ..data.pairs import ROLE_OTHER, ROLE_OWN
from .bootstrap import mean_interval, paired_bootstrap
from .judges import QJUDGER
from .panel import (
    OTHER,
    OWN,
    SAMPLE,
    PanelItem,
    distinct_pairs,
    rating_of,
    strata_items,
)
from .qjudger import checklist_name, qjudger_level3_to_level2

OTHER_VS_OWN = "other_vs_own"


def judged_item_scores(parsed: Mapping, dimension: str) -> dict | None:
    """The judge's overall rating, 0-1 reward and group scores (Attributes, Actions, Layout,
    Relations, Scene) of one parsed verdict, None when it is not a rating.

    A group's score is the mean of its applicable facets, as the parser computes it; the facets
    are grouped by their checklist names here. A group the judge marked not
    applicable is left out."""
    if parsed.get("status") != "rated":
        return None
    mapping = qjudger_level3_to_level2(dimension)
    known = set(mapping.values())
    facets: dict[str, list[float]] = {}
    for name, score in (parsed.get("facets") or {}).items():
        name = checklist_name(name, dimension)
        group = name if name in known else mapping.get(name)
        if group is not None and score is not None:
            facets.setdefault(group, []).append(float(score))
    return {
        "overall": float(parsed["rating"]["overall"]),
        "reward": float(parsed["reward"]),
        "groups": {group: sum(scores) / len(scores) for group, scores in facets.items()},
    }


def judge_dimension(judge_options: Mapping) -> str:
    """The Q-Judger dimension rated with ``[audit] judge_options`` (the defaults fill the rest)."""
    return {**QJUDGER.defaults, **dict(judge_options)}["dimension"]


def judge_groups(judge_options: Mapping) -> tuple[str, ...]:
    """The level-2 groups of the judged Q-Judger dimension, in checklist order."""
    return tuple(dict.fromkeys(qjudger_level3_to_level2(judge_dimension(judge_options)).values()))


def interval(values: Sequence[float], seed: int) -> dict[str, float]:
    mean, low, high = mean_interval(np.asarray(values), seed=seed)
    return {"mean": mean, "ci_low": low, "ci_high": high}


def paired_difference(
    before: Mapping[int, float], after: Mapping[int, float], seed: int
) -> dict[str, float | int | None]:
    """After minus before over the caption rows both have (paired bootstrap interval, caption
    rows as the resampling unit). Fewer than two shared rows give only the count."""
    rows = sorted(set(before) & set(after))
    if len(rows) < 2:
        return {"n": len(rows)}
    first = np.asarray([before[row] for row in rows], dtype=np.float64)
    second = np.asarray([after[row] for row in rows], dtype=np.float64)
    result = paired_bootstrap(second - first, seed=seed)
    return {
        "n": len(rows),
        "before_mean": float(first.mean()),
        "after_mean": float(second.mean()),
        "difference": result.mean,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "p_value": result.p_value,
    }


def judge_measures(scores: Mapping[str, dict | None], groups: Sequence[str]) -> dict[str, dict]:
    """Item key -> value of every judge measure (overall, reward, ``group:<name>``)."""
    measures = {
        "overall": {key: None if s is None else s["overall"] for key, s in scores.items()},
        "reward": {key: None if s is None else s["reward"] for key, s in scores.items()},
    }
    for group in groups:
        measures[f"group:{group}"] = {
            key: None if s is None else s["groups"].get(group) for key, s in scores.items()
        }
    return measures


def rated_items(
    records: Mapping[str, dict], items: Iterable[PanelItem], dimension: str
) -> dict[str, dict | None]:
    """Item key -> judged scores (None: invalid, truncated or never judged)."""
    result = {}
    for item in items:
        record = rating_of(records, item)
        result[item.key] = (
            None if record is None else judged_item_scores(record["parsed"], dimension)
        )
    return result


def caption_means(
    items: Iterable[PanelItem], values: Mapping[str, float | None]
) -> dict[int, float]:
    """Caption row -> mean of the rated values of the caption's items (captions without one are
    left out)."""
    sums: dict[int, list[float]] = {}
    for item in items:
        value = values.get(item.key)
        if value is not None:
            sums.setdefault(item.caption_row, []).append(float(value))
    return {row: sum(numbers) / len(numbers) for row, numbers in sums.items()}


def group_summary(
    per_group: Mapping[str, Sequence[float]], groups: Sequence[str], seed: int
) -> dict[str, dict]:
    """Each group's mean over the captions where it applies, with its caption count (the five
    Alignment groups next to the total)."""
    return {
        group: {"rated": len(per_group[group]), **interval(per_group[group], seed)}
        for group in (*groups, *(g for g in per_group if g not in groups))
        if per_group.get(group)
    }


def method_summary(
    items: Sequence[PanelItem],
    scores: Mapping[str, dict | None],
    measures: Mapping[str, Mapping[str, float | None]],
    groups: Sequence[str],
    seed: int,
) -> dict:
    """One method's rating in one stratum: its pairs, rated and unrated pairs, the captions they
    cover and the intervals (over captions) of the overall rating, the reward and the groups."""
    rated = [item for item in items if scores[item.key] is not None]
    summary: dict = {
        "pairs": len(items),
        "rated": len(rated),
        "invalid": len(items) - len(rated),
        "render_pairs": sum(item.is_render for item in items),
        "captions": len({item.caption_row for item in rated}),
    }
    if not rated:
        return summary
    overall = caption_means(rated, measures["overall"])
    summary["overall"] = interval(list(overall.values()), seed)
    summary["reward"] = interval(list(caption_means(rated, measures["reward"]).values()), seed)
    per_group = {
        group: list(caption_means(rated, measures[f"group:{group}"]).values()) for group in groups
    }
    summary["groups"] = group_summary(per_group, groups, seed)
    return summary


def paired_summary(
    strata: Mapping[str, Mapping[str, list[PanelItem]]],
    measures: Mapping[str, Mapping[str, float | None]],
    *,
    arm: str,
    control: str | None,
    seed: int,
) -> dict[str, dict]:
    """The paired differences over captions that both sides rate: for every stratum the arm's pair
    against the pair of every other method that holds the stratum (``before``), keyed by the
    stratum for the control and ``<stratum>:<method>`` for another compared arm, and inside the
    ``sample`` stratum the arm's other pictures against its own pictures of the same captions
    (``other_vs_own``: the alignment cost of a picture drawn for another caption)."""
    result: dict[str, dict] = {}

    def entry(before: list[PanelItem], after: list[PanelItem], labels: tuple[str, str]) -> dict:
        return {
            "before": labels[0],
            "after": labels[1],
            "measures": {
                name: paired_difference(
                    caption_means(before, values), caption_means(after, values), seed
                )
                for name, values in measures.items()
            },
        }

    for stratum, by_method in strata.items():
        if arm not in by_method:
            continue
        for before in by_method:
            if before != arm:
                key = stratum if before == control else f"{stratum}:{before}"
                result[key] = entry(by_method[before], by_method[arm], (before, arm))
    arm_sample = strata.get(SAMPLE, {}).get(arm, [])
    own = [item for item in arm_sample if item.role == ROLE_OWN]
    other = [item for item in arm_sample if item.role == ROLE_OTHER]
    if own and other:
        result[OTHER_VS_OWN] = entry(own, other, (OWN, OTHER))
    return result


def judge_summary(
    items: list[PanelItem],
    records: Mapping[str, dict],
    *,
    options: Mapping,
    seed: int,
    arm: str,
    control: str | None = None,
    compared: Sequence[PanelItem] = (),
) -> dict:
    """The Q-Judger summary of a panel per stratum and method (``judge.json``): overall, reward and
    group intervals over captions, the rated and invalid counts and the paired differences.
    ``records`` maps pair keys to the stored verdicts. ``compared`` are the items of other arms'
    panels (the arms ``AuditConfig.compared_with`` names): only the paired differences read
    them, over the captions both sides have a rating for."""
    groups = judge_groups(options)
    scores = rated_items(records, [*items, *compared], judge_dimension(options))
    measures = judge_measures(scores, groups)
    strata = strata_items(items)
    by_stratum = {
        stratum: {
            method: method_summary(group, scores, measures, groups, seed)
            for method, group in by_method.items()
        }
        for stratum, by_method in strata.items()
    }
    sample = strata.get(SAMPLE, {})
    return {
        "judge": QJUDGER.name,
        "arm": arm,
        "control": control,
        "panel_captions": len({item.caption_row for group in sample.values() for item in group}),
        "items": len(items),
        "distinct_pairs": len(distinct_pairs(items)),
        "methods": by_stratum.get(SAMPLE, {}),  # the sample stratum by method
        "strata": by_stratum,
        "paired": paired_summary(
            strata_items([*items, *compared]), measures, arm=arm, control=control, seed=seed
        ),
    }
