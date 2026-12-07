"""The tables of the selection of the renders: the gain of the renders of every arm that renders,
and the selection analysis written by the arm that renders every caption (``selection.analysis``).

The analysis record must have measured the main arm's render set and the stage-03 order the main
arm used (``MismatchedSelectionError`` otherwise) with the registered seed, draws and orderings.
"""

from __future__ import annotations

from typing import Any

from ..registry import METHODS, method_spec
from ..selection.analysis import ANALYSIS_SEED, DRAWS, ORDERINGS
from .errors import BadInputError, MismatchedSelectionError
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN
from .study import Profile


def _recipe(arm: str):
    return method_spec(arm).pairing


def renders_every_caption_arm(profile: Profile) -> str | None:
    """The arm of the profile whose recipe renders every caption (None when it has none)."""
    return next(
        (
            spec.name
            for spec in METHODS
            if spec.name in profile.arms()
            and spec.pairing is not None
            and spec.pairing.selection.renders_every_caption
        ),
        None,
    )


def _gain_row(gain: dict[str, Any], group: str, group_captions: int) -> Row:
    return {
        "group": group,
        "group_captions": group_captions,
        "group_mean_gain": gain["mean_gain"],
        "group_median_gain": gain["median_gain"],
        "group_share_positive": gain["share_gain_positive"],
        "group_mean_fit_sd": gain["mean_fit_sd"],
        "group_mean_fit_render": gain["mean_fit_render"],
    }


def _analysis(ctx: BuildContext, profile: Profile) -> tuple[str, dict] | None:
    """The arm that renders every caption and its selection analysis, checked against what the main
    arm's stage 04 used (``MAIN`` must be in the profile then)."""
    arm = renders_every_caption_arm(profile)
    if arm is None:
        return None
    record = ctx.records.get(profile, "selection_analysis", arm=arm)
    if (
        record["seed"] != ANALYSIS_SEED
        or record["draws"] != DRAWS
        or tuple(record["orderings"]) != ORDERINGS
    ):
        raise BadInputError(
            f"{profile.source}/04_pairing/{arm}/metrics/selection_analysis.json",
            f"was made with the seed {record['seed']}, {record['draws']} draws and the orderings "
            f"{tuple(record['orderings'])}, not the registered {ANALYSIS_SEED}, {DRAWS} and "
            f"{ORDERINGS}",
            repair=f"Run stage 04 of {arm} again (python -m caption_curation.run ... --method "
            f"{arm} --stage pairing)",
        )
    identity = ctx.records.get(profile, "pairing_identity", arm=MAIN)
    summary = ctx.records.get(profile, "pairing_summary", arm=MAIN)
    for field, main in (
        ("repair_sha256", identity["render_rows_sha256"]),
        ("order_sha256", summary["pool"]["priority"]["order_sha256"]),
    ):
        if record[field] != main:
            raise MismatchedSelectionError(field, record[field], main)
    return arm, record


def selection(ctx: BuildContext) -> Built:
    """The gain of the renders of every arm that renders: over the whole set and by group of the
    priority set, with what the profile's stage 03 fitted (pilot, leave-one-out R2, features) and,
    where the analysis exists, the predictor's R2 outside the pilot."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        arms = [arm for arm in profile.arms() if _recipe(arm) is not None and _recipe(arm).renders]
        if not arms:
            continue
        fitted: Row = {}
        if any(_recipe(arm).selection.needs_selection for arm in arms):
            stage = ctx.records.get(profile, "selection_summary")
            fitted = {
                "pilot_size": stage["pilot"]["size"],
                "loo_r2": stage["model"]["loo_r2"],
                "features": stage["features"]["columns"],
            }
        analysis = _analysis(ctx, profile)
        outside = analysis[1]["out_of_pilot"] if analysis else {}
        fitted |= {
            "out_of_pilot_captions": outside.get("captions"),
            "out_of_pilot_r2": outside.get("r2_predicted"),
        }
        for arm in arms:
            record = ctx.records.get(profile, "pairing_summary", arm=arm)
            gain, priority = record["render_gain"], record["pool"].get("priority")
            key = {"profile": profile.source, "arm": arm}
            shared = fitted | {
                "recipe_share": record["recipe"]["share"],
                "renders": record["pool"]["renders"],
                "long_caption_min_words": priority["long_caption_min_words"] if priority else None,
            }
            rows.append(key | _gain_row(gain, "all", gain["captions"]) | shared)
            for group, values in (gain["groups"] or {}).items():
                rows.append(key | _gain_row(values, group, values["captions"]) | shared)
    return Built({"selection": rows})


def orderings(ctx: BuildContext) -> Built:
    """The orderings of the selection analysis at the registered budget: the captured share of the
    gain, the mean gain, the share that gains and the rank correlation with the gain."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        found = _analysis(ctx, profile)
        if found is None:
            continue
        arm, record = found
        key = {"profile": profile.source, "arm": arm}
        rows.append(
            key
            | {
                "ordering": "all",
                "captions": record["captions"],
                "mean_gain": record["gain"]["mean"],
                "median_gain": record["gain"]["median"],
                "total_gain": record["gain"]["total"],
                "share_positive": record["gain"]["share_positive"],
            }
        )
        rows += [key | {"ordering": name} | record["orderings"][name] for name in ORDERINGS]
    return Built({"orderings": rows})


def gain_hist(ctx: BuildContext) -> Built:
    """The histogram of the gain over all captions and over the main arm's set, and the mean gain
    of the selected and of the not selected captions (the main arm's set, and what the arm that
    renders every caption renders beyond it)."""
    rows: list[Row] = []
    means: list[Row] = []
    for profile in ctx.study.profiles:
        arm = renders_every_caption_arm(profile)
        if arm is not None:
            hist = ctx.records.get(profile, "gain_hist", arm=arm)
            rows += [{"profile": profile.source, "arm": arm} | row for row in hist]
            every = ctx.records.get(profile, "pairing_summary", arm=arm)["render_gain"]
            chosen = ctx.records.get(profile, "pairing_summary", arm=MAIN)["render_gain"]
            rest = every["captions"] - chosen["captions"]
            rest_mean = (
                every["captions"] * every["mean_gain"] - chosen["captions"] * chosen["mean_gain"]
            ) / rest
            key = {"profile": profile.source, "arm": arm}
            means += [
                key
                | {"set": "selected", "captions": chosen["captions"]}
                | {"mean_gain": chosen["mean_gain"]},
                key | {"set": "not_selected", "captions": rest, "mean_gain": rest_mean},
            ]
    return Built({"gain_hist": rows, "gain_means": means})
