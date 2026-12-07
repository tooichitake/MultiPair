"""Prepared benchmark splits on disk, as stages 01 and 02 leave them: a COCO-like and a Flickr30k-
like test split and a NoCaps-like validation split with its in, near and out subsets, the images in
an order that is not the order of ``references.json``, and the CLIP feature store of each."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from caption_curation.benchmarks import benchmark_spec
from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.data.feature_store import FeatureStore
from caption_curation.data.tables import BENCHMARK_IMAGE_FIELDS, write_image_rows
from caption_curation.stages import layout
from caption_curation.utils.io import write_json

# image IDs in table order, per benchmark; NoCaps names the subset of every image
IMAGES = {
    "coco": ["c3", "c1", "c4", "c2", "c0"],
    "flickr30k": ["f2", "f0", "f1"],
    "nocaps": ["n4", "n0", "n5", "n1", "n3", "n2"],
}
SUBSETS = {"n4": "out", "n0": "in", "n5": "near", "n1": "near", "n3": "out", "n2": "in"}
WORDS = ("dog", "cat", "bus", "boat", "kite", "tree", "sky", "man", "hat", "road")


def references_of(image: str) -> list[str]:
    """Three reference captions of an image, different for every image."""
    seed = sum(map(ord, image))
    return [
        f"a {WORDS[(seed + shift) % 10]} near a {WORDS[(seed * 3 + shift) % 10]} {image}"
        for shift in range(3)
    ]


def prepared_context(tmp_path: Path, *names: str) -> RunContext:
    """A context of a COCO profile that also decodes Flickr30k and NoCaps, whose stages 01 and 02
    are complete, with the evaluated splits of the benchmarks ``names`` prepared and their feature
    stores written."""
    config = Config()
    config = dataclasses.replace(
        config,
        evaluation=dataclasses.replace(
            config.evaluation, benchmarks=("coco", "flickr30k", "nocaps")
        ),
    )
    ctx = RunContext(tmp_path, config, "training", "sync")
    for name in ("prepare", "features_assignment"):
        write_json(ctx.stage_directory(name) / "receipt.json", {"status": "complete"})
    for name in names:
        write_benchmark(ctx, name)
    return ctx


def write_benchmark(ctx: RunContext, name: str) -> None:
    """Stage 01's table, references and subsets of one benchmark and stage 02's feature store."""
    spec = benchmark_spec(name)
    ids = IMAGES[name]
    directory = layout.benchmark_dir(ctx, name, spec.split)
    write_image_rows(
        directory,
        (
            {"image_id": image, "path": f"{image}.jpg", "sha256": f"sha-{image}", "caption_row": n}
            for n, image in enumerate(ids)
        ),
        fields=BENCHMARK_IMAGE_FIELDS,
    )
    write_json(directory / "references.json", {i: references_of(i) for i in sorted(ids)})
    if spec.subsets:
        write_json(directory / "subsets.json", {image: SUBSETS[image] for image in sorted(ids)})
    features = layout.split_features_dir(
        ctx.stage_directory("features_assignment"), name, spec.split
    )
    rng = np.random.default_rng(len(ids))
    store = FeatureStore(features)
    features.mkdir(parents=True, exist_ok=True)
    for array, shape in (("clip_patches", (len(ids), 3, 4)), ("clip_global", (len(ids), 4))):
        np.save(features / f"{array}.npy", rng.standard_normal(shape).astype(np.float16))
        store.add(array, features / f"{array}.npy")
    store.save()
