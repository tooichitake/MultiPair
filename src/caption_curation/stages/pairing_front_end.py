"""The pairing stage's candidate graph: the SynC front end over the union pool, computed once per
distinct render set and shared by the arms that have it."""

from __future__ import annotations

import numpy as np

from ..context import RunContext
from ..data.feature_store import FeatureStore, RowArray
from ..retrieval import frontend
from ..utils import env
from ..utils.integrity import int64_sha256
from ..utils.io import hash_json, read_json, write_json
from . import layout
from .layout import bind_identity
from .pairing_inputs import SCHEMA, Inputs
from .pairing_render_set import render_identity

# Length of the key of a shared front end: the leading hex characters of the SHA-256 that
# ``front_end_key`` makes of the pool, the render set and the front-end settings.
FRONT_END_KEY_LENGTH = 16
ROW_BYTES = 50 * (8 + 4)  # one row of the Top-50 lists: int64 indices and float32 scores


def front_end_bytes(captions: int, images: int) -> int:
    """Disk the union front end writes: the Top-50 lists once as the running file and once in
    ``retrieval.npz`` (forward, and reverse with the running state of 51 columns) and once more as
    the prefix arrays."""
    forward, reverse = captions * ROW_BYTES, images * ROW_BYTES
    running = images * 51 * 12
    return 2 * forward + reverse + running + forward + reverse


def front_end_key(ctx: RunContext, inputs: Inputs, rows: np.ndarray, renderer: str) -> str:
    """What the union front end depends on: the pool, the render set, the renderer of the renders
    and the front-end settings. Arms with the same render set and renderer have the same key."""
    sync, models = ctx.config.sync, ctx.config.models
    return hash_json(
        {
            "schema": SCHEMA,
            "captions_sha256": inputs.captions_sha256,
            "pool_images_sha256": inputs.pool_sha256,
            "render_rows_sha256": int64_sha256(rows),
            "render": render_identity(ctx, renderer),
            "forward_k": sync.forward_k,
            "reverse_k": sync.reverse_k,
            "score_dtype": sync.score_dtype,
            "boundary_tolerance": sync.boundary_tolerance,
            "siglip_revision": models.siglip_revision,
            "sbert_revision": models.sbert_revision,
        }
    )[:FRONT_END_KEY_LENGTH]


def front_end(
    ctx: RunContext,
    inputs: Inputs,
    rows: np.ndarray,
    store: FeatureStore,
    renderer: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """The candidate graph of the arm: the union images' Top-K candidates of every caption and
    their round-trip scores. An arm without renders reads the stage-02 graph (the same kernel on
    the same inputs); otherwise the front end of the render set is computed once and shared."""
    sync = ctx.config.sync
    if not len(rows):
        candidates, scores = frontend.candidate_graph(
            inputs.stage02 / layout.PREFIX, sync.forward_k
        )
        return candidates, scores, {"source": "stage 02 prefix"}
    key = front_end_key(ctx, inputs, rows, renderer)
    directory = layout.front_end_dir(ctx, key)
    bind_identity(
        directory,
        {"schema": SCHEMA, "key": key, "render_rows": len(rows), "renderer": renderer},
        repair=f"Delete {directory} to compute the front end of this render set again",
    )
    metadata = {"source": "union front end", "key": key, "directory": str(directory)}
    done = directory / "done.json"  # the arrays exist in full only after the call returns
    if not done.is_file():
        renders = FeatureStore.open(ctx.output / layout.FEATURES)
        images = RowArray.concat([store["siglip_image"], renders["siglip_image"]])
        experiment = ctx.config.experiment
        env.require_disk(
            directory.parent,
            reserve_bytes=experiment.min_disk_free_bytes,
            expected_write_bytes=front_end_bytes(len(inputs.captions), len(images)),
            backing_mount=experiment.windows_backing_mount,
        )
        with ctx.operation("union_front_end", images=len(images)):
            frontend.retrieval_prefix(
                store["siglip_text"],
                images,
                store["sbert_text"],
                directory,
                sync,
                device=experiment.device,
            )
        write_json(done, {"images": len(images), "captions": len(inputs.captions)})
    cursor = directory / "retrieval" / "cursor.json"
    if cursor.is_file():
        retrieval = read_json(cursor)
        metadata.update(
            {
                name: retrieval.get(name)
                for name in ("forward_fallback_rows", "reverse_fallback_rows", "elapsed_seconds")
            }
        )
    candidates, scores = frontend.candidate_graph(directory, sync.forward_k)
    return candidates, scores, metadata
