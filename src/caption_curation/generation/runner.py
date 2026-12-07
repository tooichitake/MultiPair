"""Budgeted, resumable image generation: the batch loop, the forward call and JPEG publication.

The requests, seeds and identities are in ``request``, the slot records in ``ledger`` and the
JPEG publication in ``publish``. Two attempt policies share the runner:

- ``selective`` (the renders): exactly one slot per request. Every production request has
  ``attempt`` 0: a render is drawn once.
- ``initial`` (the SD1.4 pools of CC3M/SS1M): each unchanged caption is tried up to
  ``max_attempts_per_caption`` times inside its batch partition (attempt index = retry, new seed),
  and the pool job (``stop_on_exhaustion``) stops after the first partition with an exhausted
  caption, reporting the exact exhausted caption IDs. The SD1.4 redraw uses this policy name
  (it enters the seed) but draws on past a failed slot.

Per batch: reserve the slots, one forward call (one ``torch.Generator`` per request), then publish
each image as a canonical JPEG (RGB, quality 95, 4:4:4; written to a temporary file, fsynced,
reopened and checked, then linked into place; one directory fsync per batch before the outcomes are
recorded). The images of a batch are published on a small thread pool, in order; with
``writer_overlap`` (selective policy) the publication of a batch also overlaps the next forward
call (at most one pending batch). The safety flag of the SD1.4 checker fails its slot. Backend,
compiler, memory and disk faults stop the job; any other per-batch error fails that batch's slots.

Layout of ``out_dir`` (besides the ledger's records)::

    model.json                    pinned snapshot and pipeline metadata (first pipeline load)
    ledger.json                   counts after the latest invocation
    images/<slot>-<id16>.jpg      canonical pixels (consumers must read these files)
    records/session-*.jsonl       one start and one end row per invocation
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..utils import env
from ..utils.io import ShardedRecordWriter, write_json
from .ledger import GenerationOutcome, SlotLedger
from .publish import DISK_OVERHEAD_BYTES, Publisher, is_fatal
from .recipes import (
    COMPILE_MODE,
    GenerationExecutionOptions,
    GenerationSettings,
)
from .request import GenerationRequest, bind_job, validate_requests

logger = logging.getLogger(__name__)


PipelineFactory = Callable[..., tuple[Any, Path]]


# --------------------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------------------


def _seeded_generators(seeds: Sequence[int], device: str) -> list[Any]:
    """One ``torch.Generator`` per request, seeded with the slot seed."""
    import torch

    return [torch.Generator(device=device).manual_seed(seed) for seed in seeds]


def pipeline_arguments(settings: GenerationSettings) -> dict[str, Any]:
    """The recipe's keyword arguments of a pipeline call (prompts and generators are added per
    batch).

    FLUX.2 klein is step-distilled without guidance: its KV pipeline takes no ``guidance_scale``
    (the transformer has no guidance embedding and there is no classifier-free guidance), so the
    recipe's guidance value is passed to SD1.4 only. The pipeline applies the Qwen3 chat template
    and pads the prompt to ``max_sequence_length`` tokens itself.
    """
    arguments: dict[str, Any] = {
        "num_inference_steps": settings.num_inference_steps,
        "height": settings.height,
        "width": settings.width,
        "num_images_per_prompt": 1,
        "output_type": "pil",
    }
    if settings.backend == "flux2klein":
        arguments["max_sequence_length"] = settings.max_sequence_length
    else:
        arguments["guidance_scale"] = settings.guidance_scale
    return arguments


def _forward(pipe: Any, rows: list[dict], settings: GenerationSettings) -> tuple[list, Any]:
    """Images of one batch of reserved slots (one text-to-image call, one generator per row)."""
    import torch

    arguments = pipeline_arguments(settings)
    arguments["prompt"] = [row["prompt"] for row in rows]
    arguments["generator"] = _seeded_generators([row["seed"] for row in rows], settings.device)
    with torch.inference_mode():
        output = pipe(**arguments)
    images = list(output.images)
    if len(images) != len(rows):
        raise ValueError("Generation returned a different image count than the reserved batch")
    return images, getattr(output, "nsfw_content_detected", None)


def _prepare_denoiser(
    pipe: Any, settings: GenerationSettings, execution: GenerationExecutionOptions, root: Path
) -> None:
    """Compile FLUX.2 klein's transformer blocks (on first use) or install the SD1.4 TensorRT
    UNet, as declared."""
    if execution.compile_denoiser:
        import torch._dynamo

        from .flux2_pipeline import compile_blocks

        # Batch tails and the two step shapes of the KV pipeline add graphs.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        compile_blocks(pipe.transformer, COMPILE_MODE)
    if execution.denoiser_runtime == "tensorrt":
        from .tensorrt import install_tensorrt_unet

        install_tensorrt_unet(pipe, settings, execution, root)


def _open_pipeline(
    out_dir: Path,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    pixel_execution: dict | None,
    *,
    root: Path,
    cache_dir: Path | str,
    factory: PipelineFactory | None,
) -> Any:
    import torch

    from .backends import write_model_metadata

    if execution.torch_threads is not None:
        torch.set_num_threads(execution.torch_threads)
    if factory is None:
        from .backends import load_generation_pipeline as factory
    pipe, snapshot = factory(settings, cache_dir, execution=execution)
    write_model_metadata(out_dir, pipe, snapshot, settings, execution, pixel_execution)
    _prepare_denoiser(pipe, settings, execution, root)
    return pipe


def _run_batch(
    pipe: Any,
    rows: list[dict],
    settings: GenerationSettings,
    ledger: SlotLedger,
    publisher: Publisher,
    root: Path,
) -> None:
    """One forward call over reserved slots, then (possibly overlapped) publication."""
    started = time.perf_counter()
    try:
        images, safety = _forward(pipe, rows, settings)
        forward_seconds = time.perf_counter() - started
        publisher.collect()  # at most one pending batch
    except BaseException as error:
        try:
            publisher.collect()  # the previous batch's CPU work finishes first
        finally:
            ledger.settle_unfinished(rows, error, started)
        if is_fatal(error):
            raise
        logger.warning("Generation batch failed (slots charged): %s", error)
        return
    publisher.submit(
        rows,
        images,
        safety,
        settings=settings,
        root=root,
        started=started,
        forward_seconds=forward_seconds,
    )


# --------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------


def generate_images(
    requests: Sequence[GenerationRequest],
    out_dir: Path | str,
    *,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    root: Path | str,
    cache_dir: Path | str,
    pipeline_factory: PipelineFactory | None = None,
    min_free_bytes: int = 0,
    backing_mount: str = "auto",
    stop_on_exhaustion: bool = False,
) -> GenerationOutcome:
    """Generate (or resume generating) one image per request into ``out_dir``.

    ``pipeline_factory(settings, cache_dir, execution=...)`` returns
    ``(pipe, snapshot_path)`` and defaults to ``backends.load_generation_pipeline``; the pipeline is
    loaded only when a slot must be issued and freed on return. ``min_free_bytes > 0`` checks the
    disk reserve before every batch. ``stop_on_exhaustion`` (the pool job) stops after the first
    batch partition that holds an exhausted caption; otherwise every request is served.
    """
    settings = execution.effective_settings(settings)
    settings.validate()
    execution.validate(settings)
    requests = tuple(requests)
    validate_requests(requests)
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pixel_execution = execution.pixel_identity(settings)
    bind_job(out_dir, requests, settings, pixel_execution)
    ledger = SlotLedger(
        out_dir,
        requests,
        settings=settings,
        pixel_execution=pixel_execution,
        root=root,
        stop_on_exhaustion=stop_on_exhaustion,
    )
    recovered = ledger.recover()
    overlap = execution.writer_overlap and settings.attempt_policy == "selective"
    sessions = ShardedRecordWriter(out_dir / "records", prefix="session")
    sessions.append(
        {
            "event": "start",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "requests": len(requests),
            "issued_before": len(ledger.issued),
            "recovered": recovered,
            "writer_overlap": overlap,
            "execution": asdict(execution),
            "pixel_execution": pixel_execution,
            "settings": asdict(settings),
        }
    )
    sessions.flush()
    publisher = Publisher(ledger, overlap)
    pipe, status = None, "failed"
    image_bytes = settings.width * settings.height * 4 + DISK_OVERHEAD_BYTES
    try:
        for todo, retry in ledger.batches(settings.batch_size):
            if publisher.ready():
                publisher.collect()  # observe a finished writer before issuing more slots
            if min_free_bytes > 0:
                env.require_disk(
                    out_dir,
                    reserve_bytes=min_free_bytes,
                    expected_write_bytes=(len(todo) + publisher.pending_rows) * image_bytes,
                    backing_mount=backing_mount,
                )
            if pipe is None:
                pipe = _open_pipeline(
                    out_dir,
                    settings,
                    execution,
                    pixel_execution,
                    root=root,
                    cache_dir=cache_dir,
                    factory=pipeline_factory,
                )
            rows = ledger.reserve(todo, retry, getattr(pipe, "tokenizer", None))
            _run_batch(pipe, rows, settings, ledger, publisher, root)
        publisher.collect()
        status = "complete"
    except BaseException as error:
        status = "interrupted" if not isinstance(error, Exception) else "failed"
        try:
            publisher.collect()  # keep the pixels already handed to the writer
        except BaseException:
            logger.exception("Pending generation publication failed during shutdown")
        raise
    finally:
        publisher.close()
        ledger.close()
        if pipe is not None:
            import torch

            del pipe
            torch.cuda.empty_cache()
        outcome = ledger.outcome()
        sessions.append(
            {"event": "end", "status": status, "finished_unix": time.time(), **outcome.counts}
        )
        sessions.close()
        write_json(out_dir / "ledger.json", {"status": status, **outcome.counts})
    return outcome


__all__ = ["GenerationOutcome", "GenerationRequest", "generate_images", "is_fatal"]
