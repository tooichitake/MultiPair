"""Stage 01: environment check, training captions and tokens, benchmark splits, initial image pool.

Outputs (``01_prepare/``): ``tables/`` (captions.jsonl, images.jsonl, category_share.json: the
share of the training captions that mention each COCO object), ``tokens/`` (row-aligned
decoder tokens), ``benchmarks/<name>/<split>/`` (images.jsonl with each image's
``reference_mean_words``, references.json, and for NoCaps subsets.json): the evaluated split of
every benchmark of ``[evaluation] benchmarks`` and the Karpathy validation split of the source's
own benchmark (stage 02 encodes it as the real-image reference), ``assets.json`` (vocabulary,
concept embeddings, tokens), ``environment.json``, ``summary.json`` (captions, images and, per
benchmark split, its image count and a NoCaps split's image count per domain).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..benchmarks import benchmark_spec
from ..context import RunContext
from ..data.tables import BENCHMARK_IMAGE_FIELDS, write_caption_rows, write_image_rows
from ..generation.recipes import GenerationExecutionOptions, GenerationSettings
from ..ingest.benchmarks import (
    BenchmarkSplit,
    KarpathyRelease,
    karpathy_split,
    nocaps_split,
    read_karpathy,
)
from ..ingest.catalog import Catalog
from ..ingest.extension_tokens import (
    extension_token_arrays,
    locked_extension_sample,
)
from ..ingest.initial_pool import InitialPool, generated_initial_pool, released_initial_pool
from ..ingest.tokens import id_aligned_token_arrays, official_token_arrays
from ..metrics.objects import category_counts
from ..pinned_models import pinned_models
from ..registry import method_spec
from ..utils.env import ensure_java_on_path, runtime_identity, snapshot_directory
from ..utils.integrity import require
from ..utils.io import read_json, write_json
from . import layout
from .dictionaries import PREPARE_DICTIONARY
from .layout import SPACY_MODEL

logger = logging.getLogger(__name__)


@dataclass
class PrepareResult:
    captions: int
    images: int
    benchmarks: dict  # dataset -> split -> benchmark metadata
    assets: dict  # the assets.json record later stages read
    environment: dict  # the environment.json record


def check_environment(ctx: RunContext) -> dict:
    """GPU, Java and the pinned models this source loads (nothing is downloaded here). A missing
    snapshot is reported as a warning; the stage that needs it stops when it starts. The record is
    descriptive: stage 01 is shared by the profiles of a source, so ``environment.json`` lists the
    snapshots of the arms and the captioner of the profile that ran the stage first."""
    import torch

    record = {
        **runtime_identity(),
        "java": ensure_java_on_path(),
        "cuda": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        record.update(
            gpu=torch.cuda.get_device_name(0),
            vram_bytes=torch.cuda.get_device_properties(0).total_memory,
            torch_cuda=torch.version.cuda,
        )
    specs = [method_spec(method) for method in ctx.config.training.methods]
    stages = {stage for spec in specs for stage in spec.stages}
    renderers = {spec.pairing.renderer for spec in specs if spec.pairing is not None}
    cache = ctx.path(ctx.config.models.cache_directory)
    snapshots = []
    for row in pinned_models(ctx.config, stages, renderers):
        directory = snapshot_directory(cache, row["model"], row["revision"])
        present = directory.is_dir() and (not row["file"] or (directory / row["file"]).is_file())
        snapshots.append({**row, "present": present})
    spacy_path = ctx.path(SPACY_MODEL)
    snapshots.append(
        {
            "model": "spacy/en_core_web_sm",
            "revision": "pinned local pipeline",
            "needed_by": "features_assignment (concept coverage)",
            "needed": True,
            "file": None,
            "present": spacy_path.is_dir(),
        }
    )
    record["model_snapshots"] = snapshots
    missing = [row for row in snapshots if not row["present"]]
    for row in missing:
        logger.warning(
            "Model snapshot %s@%s is missing; %s %s",
            row["model"],
            row["revision"][:12],
            row["needed_by"],
            "will stop" if row["needed"] else "is not needed by this profile",
        )
    write_json(ctx.output / "environment.json", record)
    return record


def build_pool(ctx: RunContext, catalog: Catalog, options: dict) -> InitialPool:
    source = ctx.config.source.name
    if ctx.config.source.pool == "released":
        return released_initial_pool(catalog, options, source)
    extensions = options["extensions"]
    corpus = catalog.find(extensions[source], extensions[f"{source}_text_asset"])
    captions, lock = locked_extension_sample(
        corpus, source=source, count=int(extensions["count"]), seed=extensions["seed"]
    )
    lock_path = ctx.output / "sample-lock.json"
    if lock_path.is_file():
        require(
            read_json(lock_path) == lock,
            "The locked caption sample changed",
            repair="Restore the original corpus file",
        )
    write_json(lock_path, lock)
    settings = GenerationSettings.from_config(ctx.config.sd_pool, attempt_policy="initial")
    images = generated_initial_pool(
        captions,
        directory=ctx.path("data/raw") / f"synthimgcap_{source}",
        source_profile=source,
        settings=settings,
        execution=GenerationExecutionOptions.from_config(ctx.config.sd_pool_execution),
        root=ctx.root,
        cache_dir=ctx.path(ctx.config.models.cache_directory),
    )
    return InitialPool(
        captions,
        images,
        {"pool": "generated", "source": source, "sample": lock["algorithm"]},
    )


def build_tokens(
    ctx: RunContext,
    catalog: Catalog,
    options: dict,
    captions: list[dict],
    vocabulary: Path,
    karpathy: KarpathyRelease,
) -> dict:
    """Row-aligned decoder tokens of the source's own annotation (``[source] name`` keys the
    catalog's ``sync_synthimgcap`` entry of a released pool); COCO matches its captions through
    ``karpathy`` (the own benchmark's release)."""
    output = ctx.output / layout.TOKENS
    if (output / "token_identity.json").is_file():
        return read_json(output / "token_identity.json")
    if ctx.config.source.pool == "generated":
        return extension_token_arrays(output, captions, vocabulary)
    name = ctx.config.source.name
    source = options["sync_synthimgcap"][name]
    annotation = catalog.find(source["original_tokens_key"], source["original_tokens_file"])
    if name == "flickr30k":
        return id_aligned_token_arrays(output, captions, annotation, vocabulary)
    return official_token_arrays(output, captions, annotation, vocabulary, karpathy)


def _write_benchmark(directory: Path, benchmark: BenchmarkSplit) -> dict:
    """Write a benchmark split (image rows, ``references.json``, and NoCaps' ``subsets.json``);
    returns its metadata."""
    write_image_rows(
        directory,
        benchmark.image_rows,
        fields=BENCHMARK_IMAGE_FIELDS,
        metadata=benchmark.metadata,
    )
    write_json(directory / "references.json", benchmark.references)
    if benchmark.subsets is not None:
        write_json(directory / "subsets.json", benchmark.subsets)
    return benchmark.metadata


def build_benchmarks(
    ctx: RunContext, catalog: Catalog, options: dict, primary: KarpathyRelease
) -> dict:
    """The evaluated split of every benchmark of ``[evaluation] benchmarks`` (NoCaps with its
    ``subsets.json``: image_id -> in, near, out) and the Karpathy validation split of the source's
    own benchmark. Each Karpathy release is read once (the primary dataset's ``primary`` is shared
    with the token stage)."""
    record: dict[str, dict] = {}
    own = ctx.config.own_benchmark
    releases = {own: primary}

    def release_of(dataset: str) -> KarpathyRelease:
        if dataset not in releases:
            releases[dataset] = read_karpathy(catalog, options["evaluation"][dataset], dataset)
        return releases[dataset]

    def write(dataset: str, split: str, benchmark: BenchmarkSplit) -> None:
        record.setdefault(dataset, {})[split] = _write_benchmark(
            ctx.output / layout.BENCHMARKS / dataset / split, benchmark
        )

    write(
        own,
        "validation",
        karpathy_split(catalog, options["evaluation"][own], own, "validation", primary),
    )
    for name in ctx.config.evaluation.benchmarks:
        spec = benchmark_spec(name)
        entry = options["evaluation"][name]
        if spec.loader == "karpathy":
            benchmark = karpathy_split(catalog, entry, name, spec.split, release_of(name))
        elif spec.loader == "nocaps":
            benchmark = nocaps_split(catalog, entry)
        else:
            raise ValueError(f"The benchmark {name!r} has the unknown loader {spec.loader!r}")
        write(name, spec.split, benchmark)
    return record


def vocabulary_file(ctx: RunContext, catalog: Catalog, options: dict) -> Path:
    key = options["evaluation"][ctx.config.own_benchmark].get("vocabulary_key", "pcmnet_assets")
    return catalog.find(key, "vocabulary.txt")


def write_pool(ctx: RunContext, pool: InitialPool) -> None:
    write_caption_rows(ctx.output / layout.TABLES, pool.captions, metadata=pool.metadata)
    write_image_rows(ctx.output / layout.TABLES, pool.images, metadata=pool.metadata)


def write_category_share(ctx: RunContext, pool: InitialPool) -> None:
    """``tables/category_share.json``: for every COCO object, the captions of the pool that
    mention it and their share of the pool (stage 06 reads the recall of an object by it)."""
    captions, counts = category_counts(caption["text"] for caption in pool.captions)
    write_json(
        ctx.output / layout.TABLES / layout.CATEGORY_SHARE,
        {
            "captions": captions,
            "categories": {
                name: {"captions": count, "share": count / captions}
                for name, count in counts.items()
            },
        },
    )


def finalize(
    ctx: RunContext,
    catalog: Catalog,
    pool: InitialPool,
    vocabulary: Path,
    tokens: dict,
    benchmarks: dict,
    environment: dict,
) -> PrepareResult:
    """Write ``assets.json`` (what later stages read) and ``summary.json``."""

    def relative(path: Path) -> str:
        return path.relative_to(ctx.root).as_posix()

    assets = {
        "vocabulary": relative(vocabulary),
        "tag_embeddings": relative(
            catalog.find("pcmnet_assets", "coco400_embeddings_ViT-B32_with_ensemble.pickle")
        ),
        "tokens": tokens,
    }
    write_json(ctx.output / layout.ASSETS, assets)
    write_json(ctx.output / "data_dictionary.json", PREPARE_DICTIONARY)
    write_json(
        ctx.output / "summary.json",
        {"captions": len(pool.captions), "images": len(pool.images), "benchmarks": benchmarks},
    )
    return PrepareResult(len(pool.captions), len(pool.images), benchmarks, assets, environment)


def run(ctx: RunContext) -> PrepareResult:
    options, catalog = ctx.catalog, Catalog(ctx.root)
    with ctx.operation("environment"):
        environment = check_environment(ctx)
    with ctx.operation("pool"):
        pool = build_pool(ctx, catalog, options)
        write_pool(ctx, pool)
        write_category_share(ctx, pool)
    vocabulary = vocabulary_file(ctx, catalog, options)
    dataset = ctx.config.own_benchmark
    karpathy = read_karpathy(catalog, options["evaluation"][dataset], dataset)
    with ctx.operation("tokens"):
        tokens = build_tokens(ctx, catalog, options, pool.captions, vocabulary, karpathy)
    with ctx.operation("benchmarks"):
        benchmarks = build_benchmarks(ctx, catalog, options, karpathy)
    return finalize(ctx, catalog, pool, vocabulary, tokens, benchmarks, environment)
