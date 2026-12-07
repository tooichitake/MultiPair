"""The tables of the audit: the Q-Judger mean of the pairs of every audited arm by stratum, and the
paired differences over the captions two arms share.

They are ``judge.json`` of stage 07 (``strata``, ``paired``) for every arm of ``[audit] arms``; the
stage keeps its own intervals and p-values, the report prints means and differences only. The main
arm's pairs are also compared with the PCM-Net data (``paired["sample:pcmnet"]``) when the
profile audits ``pcmnet`` before the main arm; a record without it is an error that names the
rule.
"""

from __future__ import annotations

import numpy as np

from ..audit.panel import pair_key
from .errors import BadInputError, MissingStratumError
from .outputs import BuildContext, Built, Row
from .paper_layout import COCO, MAIN, ONE_IMAGE, PCMNET, SYNC
from .study import Profile

PCMNET = PCMNET  # the PCM-Net data, the arm the main arm's pairs are also compared with
ORDER_RULE = (
    "List pcmnet before the main arm in [audit] arms of the profile and audit the arms in that "
    "order (python -m caption_curation.run --config <profile> --method pcmnet --stage audit, "
    "then the main arm): the main arm's audit compares its pairs with the ratings of the arms "
    "audited before it"
)


def _judge(ctx: BuildContext, profile: Profile, arm: str) -> dict:
    """The judge file of an arm: it belongs to the arm (a file copied from another arm's directory
    is refused) and compares the arm's pairs with the registry's baseline."""
    record = ctx.records.get(profile, "judge", arm=arm)
    where = f"{profile.source}/07_audit/{arm}/judge.json"
    control = None if arm == SYNC else SYNC
    if record["arm"] != arm or record["control"] != control:
        raise BadInputError(
            where,
            f"is the audit of {record['arm']} against the control {record['control']!r}, not of "
            f"{arm} against {control!r}",
            repair=f"Audit the arm again (python -m caption_curation.run --config <profile> "
            f"--method {arm} --stage audit --resume) with [audit] control = {SYNC!r}",
        )
    if record["control"] is not None and "sample" not in record["paired"]:
        raise MissingStratumError(
            where,
            "paired['sample']",
            rule="Audit the arm again (--stage audit): it compares its pairs with its control's",
        )
    key = f"sample:{PCMNET}"
    if arm == MAIN and PCMNET in profile.audited_arms() and key not in record["paired"]:
        raise MissingStratumError(where, f"paired[{key!r}]", rule=ORDER_RULE)
    return record


def audit(ctx: BuildContext) -> Built:
    """The mean Q-Judger score (0-100) of every audited arm's pairs, by stratum."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        for arm in profile.audited_arms():
            record = _judge(ctx, profile, arm)
            for stratum, methods in record["strata"].items():
                if arm not in methods:
                    continue
                found = methods[arm]
                rows.append(
                    {
                        "profile": profile.source,
                        "arm": arm,
                        "stratum": stratum,
                        "pairs": found["pairs"],
                        "rated": found["rated"],
                        "invalid": found["invalid"],
                        "render_pairs": found["render_pairs"],
                        "captions": found["captions"],
                        "mean": found["overall"]["mean"],
                    }
                )
    return Built({"audit": rows})


def audit_paired(ctx: BuildContext) -> Built:
    """The paired differences of the audited arms' scores over the captions both sides rate."""
    rows: list[Row] = []
    for profile in ctx.study.profiles:
        for arm in profile.audited_arms():
            for key, pair in _judge(ctx, profile, arm)["paired"].items():
                overall = pair["measures"]["overall"]
                rows.append(
                    {
                        "profile": profile.source,
                        "arm": arm,
                        "key": key,
                        "stratum": key.split(":")[0],
                        "before": pair["before"],
                        "after": pair["after"],
                        "captions": overall["n"],
                        "before_mean": overall.get("before_mean"),
                        "after_mean": overall.get("after_mean"),
                        "difference": overall.get("difference"),
                    }
                )
    return Built({"audit_paired": rows})


def _ratings(ctx: BuildContext, profile: Profile) -> dict[str, float]:
    """The judge's overall rating of every rated (caption, picture) pair, by pair key."""
    found: dict[str, float] = {}
    for record in ctx.records.shards(profile, "judge_records"):
        parsed = record["parsed"]
        if parsed.get("status") == "rated" and parsed["rating"]["overall"] is not None:
            found[record["key"]] = float(parsed["rating"]["overall"])
    return found


def _pair_keys(
    ctx: BuildContext, profile: Profile, arm: str, captions: np.ndarray
) -> dict[int, list[str]]:
    """The keys of the distinct (caption, picture) pairs of an arm on ``captions``, by caption: the
    caption row and the SHA-256 of the picture, a pool picture's from the stage-01 table and a
    render's from the render listing (the stage's own ``pair_key``)."""
    pairs = ctx.records.get(profile, "pairing_pairs", arm=arm)
    renders = ctx.records.get(profile, "pairing_renders", arm=arm)
    pool = int(ctx.records.get(profile, "pairing_summary", arm=arm)["pool"]["sd_pictures"])
    chosen = np.isin(pairs["caption_row"], captions)
    distinct = np.unique(
        np.stack([pairs["caption_row"][chosen], pairs["image_row"][chosen]]).astype(np.int64),
        axis=1,
    )
    wanted = distinct[1][distinct[1] < pool]
    digests = {
        row: record["sha256"]
        for row, record in ctx.records.rows(profile, "images", wanted.tolist()).items()
    }
    keys: dict[int, list[str]] = {}
    for caption, image in distinct.T.tolist():
        digest = digests[image] if image < pool else str(renders["sha256"][image - pool])
        keys.setdefault(caption, []).append(pair_key(caption, digest))
    return keys


def judge_controls(ctx: BuildContext) -> Built:
    """The mean Q-Judger rating of the COCO audit sample's captions under the pairs of the main
    arm and of the control with one image per caption (the mean over a caption's rated pictures,
    then over the captions that have a rated picture). Only the pairs the judge rated count: the
    control's pairs are among the main arm's, so each is rated."""
    profile = ctx.study.profile(COCO)
    captions = np.asarray(
        ctx.records.get(profile, "audit_panel", arm=MAIN)["sample"]["caption_rows"], dtype=np.int64
    )
    ratings = _ratings(ctx, profile)
    rows: list[Row] = []
    for arm in (MAIN, ONE_IMAGE):
        keys = _pair_keys(ctx, profile, arm, captions)
        per_caption = [
            [ratings[key] for key in listed if key in ratings] for listed in keys.values()
        ]
        rated = [values for values in per_caption if values]
        rows.append(
            {
                "profile": COCO,
                "arm": arm,
                "sample_captions": len(captions),
                "pairs": sum(len(listed) for listed in keys.values()),
                "rated_pairs": sum(len(values) for values in per_caption),
                "captions": len(rated),
                "mean": float(np.mean([np.mean(values) for values in rated])) if rated else None,
            }
        )
    return Built({"judge_controls": rows})
