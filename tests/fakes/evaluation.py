"""Helpers shared by the stage-06 tests: image ids and one arm run.

The fake scorer of the stage tests reads the CIDEr of an image from its caption
(``fakes.fits.caption``), so no metric code runs.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from caption_curation.context import RunContext
from caption_curation.stages import evaluation as stage
from fakes.fits import arm_ctx, write_fit

FULL = ["coco", "flickr30k", "nocaps", "nocaps-in", "nocaps-near", "nocaps-out"]


@dataclasses.dataclass
class Calls:
    score: int = 0
    extended: int = 0


def with_domains(ctx: RunContext, **evaluation) -> RunContext:
    """``ctx`` for a COCO source whose benchmarks are COCO and Flickr30k."""
    config = ctx.config
    config = dataclasses.replace(
        config,
        evaluation=dataclasses.replace(
            config.evaluation, **{"benchmarks": ("coco", "flickr30k"), **evaluation}
        ),
    )
    return dataclasses.replace(ctx, config=config)


def run_arm(root: Path, method: str, **fit) -> tuple[RunContext, dict]:
    """Stage 06 of one arm whose fit is trained, as ``run --stage evaluation --method`` runs it."""
    ctx = arm_ctx(root, method)
    write_fit(ctx, method, 1234, **fit)
    ctx._write_start_receipt({}, {})
    return ctx, stage.run(ctx)
