"""The tables of the readings: every metric at the chosen windows, the curves per window and the
chosen windows themselves. They are the records of stage 06 and stage 05 in long form; nothing is
selected again here (the window of every fit and benchmark was chosen by
``evaluation.selection`` on the benchmark's own split)."""

from __future__ import annotations

from .errors import BadInputError
from .outputs import BuildContext, Built, Row
from .read import require_columns
from .study import CaptionerEntry, Profile

READING_COLUMNS = ("arm", "captioner", "seed", "domain", "window", "step", "metric", "value")


def arm_record(ctx: BuildContext, profile: Profile, entry: CaptionerEntry, arm: str) -> dict:
    """The stage-06 summary of an arm (its protocol is checked): it must name the seeds and the
    windows of the profile."""
    summary = ctx.records.get(profile, "evaluation_summary", captioner=entry.captioner, arm=arm)
    if summary["seeds"] != list(entry.seeds) or summary["windows"] != entry.windows:
        raise BadInputError(
            f"{profile.source}/{entry.captioner}/{arm}",
            f"was read with seeds {summary['seeds']} and {summary['windows']} windows, the "
            f"profile has {list(entry.seeds)} and {entry.windows}",
            repair="Run stage 06 of the arm again (python -m caption_curation.run ... --stage "
            "evaluation --resume)",
        )
    return summary


def results_long(ctx: BuildContext) -> Built:
    """``readings.csv`` of every arm: seed rows and the mean over the seeds, native scale."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            arm_record(ctx, profile, entry, arm)
            readings = ctx.records.get(profile, "readings", captioner=entry.captioner, arm=arm)
            require_columns(
                f"{profile.source}/{entry.captioner}/{arm} readings.csv", readings, READING_COLUMNS
            )
            seeds = {row["seed"] for row in readings}
            if seeds != {*entry.seeds, "mean"}:
                raise BadInputError(
                    f"{profile.source}/{entry.captioner}/{arm} readings.csv",
                    f"holds the seeds {sorted(map(str, seeds))}, the profile trains "
                    f"{list(entry.seeds)} (and the mean)",
                    repair="Run stage 06 of the arm again",
                )
            rows += [
                {"profile": profile.source, "captioner": entry.captioner, **row} for row in readings
            ]
    return Built({"results_long": rows})


def windows_long(ctx: BuildContext) -> Built:
    """``windows.csv`` of every arm in long form, with the window length of the fit's budget."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            arm_record(ctx, profile, entry, arm)
            budget = ctx.records.get(
                profile, "training_summary", captioner=entry.captioner, arm=arm
            )["budget"]
            windows = ctx.records.get(profile, "windows", captioner=entry.captioner, arm=arm)
            for row in windows:
                if row["step"] != budget["milestones"][row["window"] - 1]:
                    raise BadInputError(
                        f"{profile.source}/{entry.captioner}/{arm} windows.csv",
                        f"window {row['window']} ends at step {row['step']}, the budget of the "
                        f"fit says {budget['milestones'][row['window'] - 1]}",
                        repair="Train and read the arm again: the windows belong to one budget",
                    )
                rows.append(
                    {
                        "profile": profile.source,
                        "captioner": entry.captioner,
                        "arm": row["arm"],
                        "seed": row["seed"],
                        "window": row["window"],
                        "step": row["step"],
                        "steps_per_window": budget["steps_per_window"],
                        "domain": row["domain"],
                        "metric": "CIDEr",
                        "value": row["CIDEr"],
                    }
                )
    return Built({"windows_long": rows})


def checkpoint_choice(ctx: BuildContext) -> Built:
    """``selection.csv`` of stage 06 of every arm: the chosen window of every fit and benchmark."""
    rows: list[Row] = []
    for profile, entry in ctx.fits():
        for arm in entry.arms:
            arm_record(ctx, profile, entry, arm)
            chosen = ctx.records.get(profile, "chosen_windows", captioner=entry.captioner, arm=arm)
            rows += [{"profile": profile.source, **row} for row in chosen]
    return Built({"checkpoint_choice": rows})
