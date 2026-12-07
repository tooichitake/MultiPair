"""Tables of the audit summaries for the stage notebook (pandas DataFrames)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..registry import method_title


def interval_text(entry: Mapping | None, scale: float = 1.0, digits: int = 1) -> str:
    """ "mean [low, high]" of a ``{mean, ci_low, ci_high}`` entry (a dash when absent)."""
    if not entry:
        return "-"
    values = (scale * entry["mean"], scale * entry["ci_low"], scale * entry["ci_high"])
    return f"{values[0]:.{digits}f} [{values[1]:.{digits}f}, {values[2]:.{digits}f}]"


def _stratum_method_index(section: Mapping) -> list[tuple[str, str]]:
    return [
        (stratum, method) for stratum, methods in section["strata"].items() for method in methods
    ]


def judge_table(judge: Mapping) -> pd.DataFrame:
    """Q-Judger overall rating (0-100, "mean [low, high]", the interval over captions) per stratum
    and method (the registry title), with the pairs, the rated and invalid pair counts, the
    captions and the renders."""
    rows = {
        (stratum, method_title(method)): {
            "pairs": values["pairs"],
            "rated": values["rated"],
            "invalid": values["invalid"],
            "captions": values["captions"],
            "renders": values["render_pairs"],
            "overall": interval_text(values.get("overall")),
        }
        for stratum, method in _stratum_method_index(judge)
        for values in (judge["strata"][stratum][method],)
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def judge_group_table(judge: Mapping, groups: Sequence[str]) -> pd.DataFrame:
    """The five Alignment groups per stratum and method (the registry title) as ``mean (captions
    it applies to)``: the number in brackets counts captions, not pairs."""
    rows = {}
    for stratum, method in _stratum_method_index(judge):
        values = judge["strata"][stratum][method]
        entries = values.get("groups", {})
        rows[(stratum, method_title(method))] = {
            group: (
                f"{entries[group]['mean']:.1f} ({entries[group]['rated']})"
                if group in entries
                else "-"
            )
            for group in groups
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def paired_table(section: Mapping) -> pd.DataFrame:
    """Before and after of every paired comparison (a stratum's arm pair against the control's
    pair of the same captions, or against another audited arm's: ``<stratum>:<arm>``;
    ``other_vs_own``: the arm's other pictures against its own) with the paired difference and its
    bootstrap interval over captions, per measure."""
    rows = {}
    for name, entry in section.get("paired", {}).items():
        for measure, values in entry["measures"].items():
            if measure == "reward":
                continue  # the 0-1 copy of the overall rating
            full = "difference" in values
            rows[
                (name, f"{method_title(entry['after'])} - {method_title(entry['before'])}", measure)
            ] = {
                "captions": values["n"],
                "before": f"{values['before_mean']:.1f}" if full else "-",
                "after": f"{values['after_mean']:.1f}" if full else "-",
                "difference [95% CI]": (
                    f"{values['difference']:+.1f} "
                    f"[{values['ci_low']:+.1f}, {values['ci_high']:+.1f}]"
                    if full
                    else "-"
                ),
                "p": f"{values['p_value']:.3f}" if full else "-",
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def diversity_table(diversity: Mapping) -> pd.DataFrame:
    """The diversity block of the arm and of its control side by side (one column each)."""
    columns = {
        method_title(diversity["method"]): diversity["arm"],
        **(
            {method_title(diversity["control_method"]): diversity["control"]}
            if diversity.get("control")
            else {}
        ),
    }
    rows = {
        "pairs": lambda d: d["pairs"],
        "captions with a pair": lambda d: d["captions_with_pairs"],
        "pictures per caption": lambda d: f"{d['mean_pictures_per_caption']:.3f}",
        "unique pictures": lambda d: d["unique_pictures"],
        "unique renders": lambda d: d["unique_render_pictures"],
        "pairs on a render": lambda d: f"{d['render_pair_share']:.4f}",
        "effective images": lambda d: f"{d['reuse']['effective_images']:.0f}",
        "max reuse": lambda d: d["reuse"]["max_reuse"],
        "word JS to source": lambda d: _js(d["words"]),
        "concept JS to source": lambda d: _js(d.get("concepts")),
    }
    return pd.DataFrame(
        {
            name: {label: read(block) for label, read in rows.items()}
            for name, block in columns.items()
        }
    )


def _js(terms: Mapping | None) -> str:
    value = None if not terms else terms.get("js_to_source")
    return "-" if value is None else f"{value:.5f}"


def human_tables(human: Mapping) -> tuple[pd.Series, pd.DataFrame]:
    """The scalar fields of the human export and its strata as a table (items and distinct
    pairs per stratum)."""
    scalars = pd.Series(
        {k: v for k, v in human.items() if k not in ("strata", "strata_pairs", "methods")}
    )
    strata = pd.DataFrame(
        {"items": human.get("strata", {}), "distinct pairs": human.get("strata_pairs", {})}
    )
    return scalars, strata
