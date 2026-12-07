"""The vocabulary of the synthetic run tree of the report tests: sizes, the spec of a source, seeded
numbers, the writers of the record formats and the statistics of a set of pairs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from caption_curation.registry import METHOD_NAMES

CAPTIONS, IMAGES, PILOT = 1000, 12, 100


def bank_directory(source: str, renderer: str) -> str:
    """The render bank of a source below the project root (the stage-04 summary names it)."""
    return f"data/raw/synthimgcap_{source}_{renderer}"


@dataclass(frozen=True)
class SourceSpec:
    run: str
    captioners: dict[str, tuple[str, ...]]
    benchmarks: tuple[str, ...] = ("coco", "flickr30k", "nocaps")
    seeds: tuple[int, ...] = (1234, 1235, 1236)
    windows: int = 3
    extended: bool = True
    audit_arms: tuple[str, ...] = ()
    pictures: bool = False  # write the pictures and records the example figures read


# The noise of an arm is seeded by a stable key, not by its id, so that the expected values of the
# tests do not change when an arm is renamed.
SEED_KEY = {
    "pcmnet": "original",
    "repair": "tiered_ownplus",
    "repair_no_render": "norender_ownplus",
    "repair_argmax": "tiered_argmax",
    "repair_no_reuse": "tiered_ownplus_w0",
    "repair_random": "randomset_ownplus",
    "repair_all": "tiered_ownplus_s100",
    "repair_sd14": "tiered_ownplus_sd14",
}


def seed_of(*parts: object) -> np.random.Generator:
    key = "/".join(map(str, parts))
    for current, before in SEED_KEY.items():
        key = re.sub(rf"\b{current}\b", before, key)
    digest = hashlib.sha256(key.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def level(*parts: object) -> float:
    """A deterministic number in [0, 1) of the parts."""
    return float(seed_of(*parts).random())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(text.getvalue(), encoding="utf-8")


def invocation_log(directory: Path, *, interrupted: bool = False) -> None:
    """A stage's receipt and invocation log: a first start that ended, optionally one that never
    ended, and a last one (so that the sum differs from the last invocation)."""
    receipt = {
        "status": "complete",
        "device": "cpu",
        "wall_seconds": 7.0,
        "io": {"read_bytes": 10, "write_bytes": 4096},
    }
    write_json(directory / "receipt.json", receipt)
    events = [
        {"event": "start", "started_unix": 100.0},
        {"event": "failed", "finished_unix": 130.0},
    ]
    if interrupted:
        events.append({"event": "start", "started_unix": 140.0})
    events += [
        {"event": "start", "started_unix": 200.0},
        {"event": "complete", "finished_unix": 207.0},
    ]
    write_jsonl(directory / "invocations.jsonl", events)


def stats(arm: str, source: str) -> dict:
    """The data-side summary of a set of pairs: consistent with its histogram."""
    scale = 1 + METHOD_NAMES.index(arm)
    uses = np.array([*[300, 400, 200, 100, 0, 50][: 4 + scale % 3], 10], dtype=np.int64)
    pairs = int((uses * np.arange(len(uses))).sum())
    unique = int(uses[1:].sum())
    return {
        "pairs": pairs,
        "unique_images": unique,
        "pool_images": CAPTIONS,
        "max_reuse": len(uses) - 1,
        "entropy_nats": 5.0,
        "effective_images": 123.4 + scale,
        "images_used_once_share": float(uses[1] / unique),
        "histogram": uses,
    }
