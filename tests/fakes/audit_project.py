"""A twelve-caption source for the audit stage: the prepare tables, the pool pictures, SynC's pairs,
a render arm's pairs with the ``renders.npz`` its pairing stage writes (made by the stage's own
``render_columns``) and a render bank of four renders, all tiny and real files, plus the judge
stand-in.

The render arm gives every caption its own picture (role 1; the render for captions 1, 3, 5 and 7,
the SD picture for the others) and every even caption the SD picture of the next caption as its
other picture (role 2). SynC keeps every caption but ``DROPPED`` with its SD picture. So the arm's
own SD pair of a caption is SynC's pair (the same caption and picture), and the arm's render pairs
have no counterpart in SynC.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from caption_curation.audit import judges
from caption_curation.config import FLUX_4B, AuditConfig, Config
from caption_curation.context import RunContext
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.render.bank import RenderBank
from caption_curation.stages import layout, pairing_render_set
from caption_curation.utils.io import save_npz, write_json, write_jsonl
from caption_curation.utils.memory import MemoryWatchdog
from caption_curation.vlm.engine import VLMEngine
from fakes.pairs import make_pairs
from fakes.pipeline import FakeJudge
from fakes.renders import make_base_part

NUM_CAPTIONS = 12
RENDERED = (1, 3, 5, 7)  # captions with a render in the bank (union image rows 12..15)
DROPPED = 9  # the caption SynC does not keep
ARM = "repair_random"
COMPLETE = {"status": "complete"}
WORDS = [
    *["alpha", "beta", "gamma", "delta", "epsilon", "zeta"],
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "omicron",
]


def sync_pairs() -> Pairs:
    rows = [row for row in range(NUM_CAPTIONS) if row != DROPPED]
    return make_pairs(rows, rows, [0] * len(rows))


def arm_pairs() -> Pairs:
    rows, images, origin, role = [], [], [], []
    for caption in range(NUM_CAPTIONS):
        if caption in RENDERED:
            rows.append(caption)
            images.append(NUM_CAPTIONS + RENDERED.index(caption))
            origin.append(1)
        else:
            rows.append(caption)
            images.append(caption)
            origin.append(0)
        role.append(ROLE_OWN)
        if caption % 2 == 0:
            rows.append(caption)
            images.append((caption + 1) % NUM_CAPTIONS)
            origin.append(0)
            role.append(ROLE_OTHER)
    return make_pairs(rows, images, origin, role)


def rating_of(row: Mapping[str, Any]) -> str:
    """The rating the fake judge gives a pair: 50 + its caption row, 10 more for a render and 5
    more for the SD picture of another caption."""
    caption_row = int(row["key"].split(":")[1])
    path = row["image_path"]
    if "flux4b" in path:
        return str(50 + caption_row + 10)
    picture = int(Path(path).stem)
    return str(50 + caption_row + (5 if picture != caption_row else 0))


def parse_rating(contract: dict, raw: str | None, *, truncated: bool = False) -> dict:
    value = float(raw)
    return {
        "status": "rated",
        "rating": {"overall": value},
        "reward": value / 100,
        "facets": {"Attributes": value},
    }


def patch_judge(
    monkeypatch: pytest.MonkeyPatch,
    judge_fn: Callable[[Mapping[str, Any]], str] = rating_of,
    *,
    real_parser: bool = False,
) -> list[FakeJudge]:
    """Replace the judge engine by a fake that answers by ``judge_fn``; returns the fakes created
    (their ``judged`` lists name the pairs they were asked). The answers are numbers the fake
    parser reads, unless ``real_parser`` keeps ``judges.parse_judgment`` (then ``judge_fn``
    answers in the judge's own format)."""
    engines: list[FakeJudge] = []

    def for_audit(
        cls: type,
        root: Path,
        config: AuditConfig,
        work_dir: Path | str,
        *,
        cache_directory: str = "models/huggingface",
        watchdog: MemoryWatchdog | None = None,
    ) -> FakeJudge:
        engine = FakeJudge(
            root,
            config,
            work_dir,
            cache_directory=cache_directory,
            watchdog=watchdog,
            judge_fn=judge_fn,
        )
        engines.append(engine)
        return engine

    monkeypatch.setattr(VLMEngine, "for_audit", classmethod(for_audit))
    if not real_parser:
        monkeypatch.setattr(judges, "parse_judgment", parse_rating)
    return engines


def audit_config(**audit: Any) -> Config:
    base = {
        "sample_pairs": 14,
        "render_pairs": 3,
        "human_sample_pairs": 4,
        "human_render_pairs": 2,
        "arms": ("sync", ARM),
        "seed": 3,
    }
    config = Config()
    return dataclasses.replace(config, audit=AuditConfig(**{**base, **audit}))


def build_audit_project(root: Path, arm: str = ARM, **audit: Any) -> Config:
    """Write the prepare tables, pool pictures, stage-02 pairs, the arm's pairing outputs, the
    render bank and a complete evaluation of every audited arm under ``root``; returns the
    configuration."""
    config = audit_config(**{"arms": ("sync", arm), **audit})
    ctx = RunContext(root, config, "audit")
    prepare = ctx.stage_directory("prepare")
    write_json(prepare / "receipt.json", COMPLETE)
    texts = [f"caption {word}" for word in WORDS]
    ids = [f"c{i}" for i in range(NUM_CAPTIONS)]
    write_jsonl(
        prepare / layout.TABLES / "captions.jsonl",
        [{"caption_id": cid, "text": text} for cid, text in zip(ids, texts, strict=True)],
    )
    write_jsonl(
        prepare / layout.TABLES / "images.jsonl",
        [
            {"image_id": f"i{i}", "path": f"pool/{i}.jpg", "sha256": f"s{i}", "caption_row": i}
            for i in range(NUM_CAPTIONS)
        ],
    )
    (root / "pool").mkdir(parents=True, exist_ok=True)
    for index in range(NUM_CAPTIONS):
        Image.new("RGB", (8, 8), (index * 20, 40, 0)).save(root / "pool" / f"{index}.jpg")
    bank = config.render.bank_path(root, config.source.name)
    bank.mkdir(parents=True)
    make_base_part(bank, RENDERED, ids, texts)

    stage02 = ctx.stage_directory("features_assignment")
    write_json(stage02 / "receipt.json", COMPLETE)
    sync_pairs().save(layout.method_dir(stage02, "sync") / "pairs.npz")
    pairing = ctx.stage_directory("pairing", arm)
    write_json(pairing / "receipt.json", COMPLETE)
    arm_pairs().save(pairing / "pairs.npz")
    save_npz(  # the file the real pairing stage writes, made by its own function
        pairing / layout.RENDER_ROWS,
        **pairing_render_set.render_columns(
            RunContext(root, config, "pairing", arm),
            np.asarray(RENDERED, dtype=np.int64),
            NUM_CAPTIONS,
            FLUX_4B,
        ),
    )
    assert len(RenderBank(bank)) == len(RENDERED)
    for audited in config.audit.arms:
        write_json(ctx.stage_directory("evaluation", audited) / "receipt.json", COMPLETE)
    return config
