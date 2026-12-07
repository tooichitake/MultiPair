"""The render bank and the draw/encode wiring a stage needs: stage 03 draws the pilot's renders and
stage 04 the arm's. The functions know the run context (paths, configuration, operations); the
bank, the generator and the encoders are in ``render``."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..context import RunContext
from ..data.tables import CaptionTable
from ..render.bank import RenderBank
from ..render.draw import GenerateFn, render_generation, runner_generate
from ..render.encode import EncodeFn, open_bank, picture_encoder
from ..render.ensure import EnsureReport, ensure_renders

# Renders whose JPEG bytes are hashed again before a stage reads the bank (gate R): drawn from the
# renders the stage itself asks for, not from the whole bank.
VERIFIED_PICTURES = 100


def render_bank(ctx: RunContext, renderer: str) -> RenderBank:
    """The render bank of the source for ``renderer`` (``[render] bank_directory``, or for the
    SD1.4 redraw ``[redraw] bank_directory``), tagged with the encoders that fill it. Opening it
    reads nothing; the COCO FLUX bank covers every caption row."""
    return open_bank(ctx.config.render_bank_path(ctx.root, renderer), ctx.config.models)


def make_generate(ctx: RunContext, renderer: str) -> GenerateFn:
    """The generator of the renders of ``renderer`` (FLUX.2-klein-4B, or SD1.4 for the redraw): a
    child process per call, so the GPU is free again before an encoder loads. Nothing is loaded
    until the first call, and ``ensure_renders`` calls it only for a row the bank lacks (tests
    replace this function with a fake)."""
    settings, execution = render_generation(ctx.config, renderer)
    models, experiment = ctx.config.models, ctx.config.experiment
    return runner_generate(
        settings,
        execution,
        root=ctx.root,
        cache_dir=ctx.path(models.cache_directory),
        min_free_bytes=experiment.min_disk_free_bytes,
        backing_mount=experiment.windows_backing_mount,
        isolated=True,
    )


def make_encode(ctx: RunContext) -> EncodeFn:
    """The encoder of new renders (CLIP B/32 maps and the SigLIP2 vector; tests replace it)."""
    return picture_encoder(ctx.config.models, ctx.root, ctx.config.experiment.device)


def ensure_stage_renders(
    ctx: RunContext,
    bank: RenderBank,
    rows: np.ndarray,
    captions: CaptionTable,
    renderer: str,
) -> EnsureReport:
    """Make sure the bank holds a render of every caption row in ``rows``. A bank that covers them
    (always so on COCO) is only read; the missing ones are drawn in committed chunks."""
    settings, execution = render_generation(ctx.config, renderer)
    experiment = ctx.config.experiment
    with ctx.operation("ensure_renders", rows=len(rows), renderer=renderer):
        return ensure_renders(
            bank,
            rows,
            captions.ids,
            captions.texts,
            settings=settings,
            execution=execution,
            generate=make_generate(ctx, renderer),
            encode=make_encode(ctx),
            root=ctx.root,
            chunk_size=ctx.config.render.chunk_size,
            min_free_bytes=experiment.min_disk_free_bytes,
            backing_mount=experiment.windows_backing_mount,
        )


def ensure_and_verify_renders(
    ctx: RunContext,
    bank: RenderBank,
    rows: np.ndarray,
    captions: CaptionTable,
    renderer: str,
) -> dict:
    """``ensure_stage_renders`` and the gate R sample of the bytes of ``rows``' own renders
    (``VERIFIED_PICTURES`` of them hashed again), as the record both stages keep."""
    report = dataclasses.asdict(ensure_stage_renders(ctx, bank, rows, captions, renderer))
    report["verified_pictures"] = bank.verify_pictures(VERIFIED_PICTURES, caption_rows=rows)
    return report
