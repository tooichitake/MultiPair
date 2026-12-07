"""Stage 07 of the synthetic run tree: the judge file of every audited arm."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from caption_curation.audit.panel import pair_key
from caption_curation.registry import MAIN_METHOD, method_spec
from fakes import report_paths as paths
from fakes.report_pictures import KEPT
from fakes.report_records import SourceSpec, level, write_json, write_jsonl

PANEL = KEPT[:40]  # the captions of the audit sample of the main arm


def audit_mean(arm: str, stratum: str, source: str) -> float:
    """The Q-Judger mean the judge file of an arm holds for its own pairs of a stratum, in a
    source."""
    return 60.0 + level(source, arm, stratum) * 10


def write_audit(
    run: Path, source: str, arm: str, spec: SourceSpec, rated_of: Callable[[str, str, str], dict]
) -> None:
    """The judge file of an arm: its strata (``rated_of(source, arm, stratum)`` is what the file
    holds for an arm's pairs of a stratum) and its paired differences with the control and with
    the arms audited before it."""
    directory = paths.arm_directory(run, "audit", arm)
    control = None if arm == "sync" else "sync"
    method = method_spec(arm)
    strata = {"sample": ["sample"]}
    if method.pairing is not None and method.pairing.renders:
        strata = {
            s: [s] for s in ("sample", "own", "other", "render", "render_own", "render_other")
        }
    found: dict = {}
    for stratum in strata:
        # the control's pairs of the same captions are listed first, as the real record has them
        found[stratum] = {} if control is None else {control: rated_of(source, control, stratum)}
        found[stratum][arm] = rated_of(source, arm, stratum)
    paired = {}
    if control:
        for stratum in strata:
            paired[stratum] = paired_difference(source, control, arm)
        earlier = [a for a in spec.audit_arms[: spec.audit_arms.index(arm)] if a != "sync"]
        for other in earlier:
            paired[f"sample:{other}"] = paired_difference(source, other, arm)
        if arm == MAIN_METHOD and "other_vs_own" not in paired:
            paired["other_vs_own"] = paired_difference(source, "own", "other")
    write_json(
        directory / "judge.json",
        {"arm": arm, "control": control, "strata": found, "paired": paired},
    )


def rated(source: str, arm: str, stratum: str) -> dict:
    """What a judge file holds for an arm's pairs of a stratum."""
    return {
        "pairs": 1997,
        "rated": 1990,
        "invalid": 7,
        "render_pairs": 5,
        "captions": 800,
        "overall": {"mean": audit_mean(arm, stratum, source)},
    }


def paired_difference(source: str, before: str, after: str) -> dict:
    low = round(60.0 + level(source, before, "paired") * 10, 1)
    high = round(low + (level(source, before, after) - 0.3) * 6, 1)
    return {
        "before": before,
        "after": after,
        "measures": {
            "overall": {
                "n": 800,
                "before_mean": low,
                "after_mean": high,
                "difference": round(high - low, 1),
                "ci_low": 0.4,
                "ci_high": 2.6,
                "p_value": 0.01,
            }
        },
    }


def rating_of(key: str) -> float | None:
    """The rating the judge gave the pair of a key, none for every tenth pair (an invalid
    response)."""
    number = int(key.rsplit(":", 1)[1], 16)
    return None if number % 10 == 0 else float(40 + number % 60)


def arm_pair_keys(run: Path, arm: str) -> dict[int, list[str]]:
    """The keys of the distinct (caption, picture) pairs of an arm on the panel's captions, by
    caption: a pair is keyed by the caption row and the SHA-256 of its picture (a pool picture's
    from the image table, a render's from the render listing), as the stage keys it."""
    prepare = paths.stage(run, "prepare") / "tables" / "images.jsonl"
    pool = [json.loads(line)["sha256"] for line in prepare.read_text().splitlines()]
    directory = paths.arm_directory(run, "pairing", arm)
    pairs, renders = np.load(directory / "pairs.npz"), np.load(directory / "renders.npz")
    digests = [*pool, *map(str, renders["sha256"])]
    found = {
        (int(caption), int(image))
        for caption, image in zip(pairs["caption_row"], pairs["image_row"], strict=True)
        if int(caption) in PANEL
    }
    keys: dict[int, list[str]] = {}
    for caption, image in sorted(found):
        keys.setdefault(caption, []).append(pair_key(caption, digests[image]))
    return keys


ONE_IMAGE_ARM = "repair_one_image"  # the control the judge also rates


def write_judge_records(run: Path) -> None:
    """The panel of the main arm's audit sample and the judge's records of the pairs of its
    captions under the main arm and under the control with one image per caption."""
    keys = {
        key
        for arm in (MAIN_METHOD, ONE_IMAGE_ARM)
        for key in (k for listed in arm_pair_keys(run, arm).values() for k in listed)
    }
    rows = []
    for key in sorted(keys):
        rating = rating_of(key)
        parsed = {"status": "rated", "rating": {"overall": rating}}
        if rating is None:
            parsed = {"status": "invalid_response", "rating": None}
        rows.append(
            {"key": key, "caption": "a caption", "image_path": "a picture", "parsed": parsed}
        )
    write_jsonl(paths.stage(run, "audit") / "judge" / "records" / "part-000000.jsonl", rows)
    write_json(
        paths.arm_directory(run, "audit", MAIN_METHOD) / "panel.json",
        {"sample": {"methods": [MAIN_METHOD], "caption_rows": PANEL}},
    )
