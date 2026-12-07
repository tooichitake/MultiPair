"""The cost table: wall seconds, bytes written, the device, the training seconds, the pictures
drawn and the retrieval seconds of every stage of every profile and arm.

Wall seconds are summed over the invocations of a stage (``invocations.jsonl``: each ``start`` to
its ``complete`` or ``failed``; a resumed stage counts every start, not the last, and an invocation
that never ended is counted in ``interrupted_starts`` and adds no seconds), because the receipt
holds the last invocation only. Bytes written are the last invocation's too (its receipt), from the
process's own counters or, where the kernel offers none, from the whole disk (``io_scope``). The
retrieval of a front end that several arms share (``front_end.json`` key) is counted once, in the
row of the first of them in registry order, which names the others in ``shared_with``. The render
banks of r22 were all drawn before it, so no record carries a render speed: a row of an arm whose
bank held every render says ``bank reused``.
"""

from __future__ import annotations

from typing import Any

from ..registry import STAGE_AUDIT, STAGE_PAIRING, STAGE_SELECTION, method_spec
from .outputs import BuildContext, Built, Row, mean
from .read import Records
from .study import CaptionerEntry, Profile

BANK_REUSED = "bank reused"
UNION_FRONT_END = "union front end"


def seconds_of(invocations: list[dict[str, Any]]) -> tuple[float, int, int]:
    """(wall seconds, invocations, interrupted starts) of an invocation log."""
    total, started, begin, interrupted = 0.0, 0, None, 0
    for event in invocations:
        if event["event"] == "start":
            interrupted += begin is not None  # the one before it never ended
            begin, started = event["started_unix"], started + 1
        elif event["event"] in ("complete", "failed") and begin is not None:
            total, begin = total + event["finished_unix"] - begin, None
    return total, started, interrupted + (begin is not None)


def _stage_row(
    records: Records,
    profile: Profile,
    stage: str,
    captioner: str | None = None,
    arm: str | None = None,
) -> Row:
    fields = {"captioner": captioner, "arm": arm}
    receipt = records.get(profile, f"receipt:{stage}", **fields)
    seconds, started, interrupted = seconds_of(
        records.get(profile, f"invocations:{stage}", **fields)
    )
    written = receipt.get("io", {})
    return {
        "profile": profile.source,
        "captioner": captioner,
        "arm": arm,
        "stage": stage,
        "wall_seconds": seconds,
        "invocations": started,
        "interrupted_starts": interrupted,
        "bytes_written": written.get("write_bytes"),
        "io_scope": "disk" if written.get("disk_scope") else "process",
        "device": receipt.get("device"),
    }


def _renders(ensure: dict[str, Any] | None) -> Row:
    """The pictures an arm's stage drew, from the ``renders.ensure`` record (null: no renders)."""
    if ensure is None:
        return {}
    reused = ensure["device"] == "none" or not ensure["drawn"]
    return {
        "renders": BANK_REUSED if reused else "drawn",
        "render_device": ensure["device"],
        "pictures_drawn": ensure["drawn"],
        "images_per_second": ensure["images_per_second"],
    }


def _front_ends(records: Records, profile: Profile) -> dict[str, tuple[str, float, list[str]]]:
    """For every arm that reads a union front end: its key, the retrieval seconds and the arms it
    shares them with; only the first arm of a key (registry order) carries the seconds."""
    groups: dict[str, list[tuple[str, float]]] = {}
    for arm in profile.arms():
        recipe = method_spec(arm).pairing
        if recipe is None:
            continue
        record = records.get(profile, "front_end", arm=arm)
        if record["source"] == UNION_FRONT_END:
            groups.setdefault(record["key"], []).append((arm, record["elapsed_seconds"]))
    found: dict[str, tuple[str, float, list[str]]] = {}
    for key, members in groups.items():
        first, seconds = members[0]
        found[first] = (key, seconds, [arm for arm, _ in members[1:]])
        for arm, _ in members[1:]:
            found[arm] = (key, None, [])
    return found


def cost(ctx: BuildContext) -> Built:
    """One row per stage of every profile (source stages, the audit included, once; arm stages
    once per arm and captioner)."""
    rows: list[Row] = []
    records = ctx.records
    for profile in ctx.study.profiles:
        priority = any(
            (recipe := method_spec(arm).pairing) is not None and recipe.selection.needs_selection
            for arm in profile.arms()
        )
        for stage in ("prepare", "features_assignment", *((STAGE_SELECTION,) if priority else ())):
            row = _stage_row(records, profile, stage)
            if stage == STAGE_SELECTION:
                row |= _renders(records.get(profile, "pilot_renders"))
            rows.append(row)
        front_ends = _front_ends(records, profile)
        for arm in profile.arms():
            if method_spec(arm).pairing is not None:
                row = _stage_row(records, profile, STAGE_PAIRING, arm=arm)
                summary = records.get(profile, "pairing_summary", arm=arm)
                row |= _renders(summary["renders"] and summary["renders"]["ensure"])
                key, seconds, shared = front_ends.get(arm, (None, None, []))
                row |= {
                    "front_end_key": key,
                    "retrieval_seconds": seconds,
                    "shared_with": ";".join(shared) or None,
                }
                rows.append(row)
        for entry in profile.captioners:
            rows += _arm_rows(records, profile, entry)
        if profile.audited_arms():
            rows.append(_stage_row(records, profile, STAGE_AUDIT))
    return Built({"cost": rows})


def _arm_rows(records: Records, profile: Profile, entry: CaptionerEntry) -> list[Row]:
    rows: list[Row] = []
    for arm in entry.arms:
        training = _stage_row(records, profile, "training", entry.captioner, arm)
        seconds = [
            records.get(profile, "job", captioner=entry.captioner, arm=arm, seed=seed)[
                "train_seconds"
            ]
            for seed in entry.seeds
        ]
        rows.append(training | {"train_seconds": mean(seconds)})
        rows.append(_stage_row(records, profile, "evaluation", entry.captioner, arm))
    return rows
