"""Benchmark splits (complete populations, no lock): the Karpathy validation and test splits of COCO
and Flickr30k, and the NoCaps validation set (its official evaluated split, with its in, near and
out-of-domain images as subsets)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..benchmarks import benchmark_spec
from ..data.tables import image_record, stable_source_id
from ..metrics.concepts import words
from ..utils.integrity import require, sha256_file
from ..utils.io import read_json
from .catalog import Catalog, ImageFile

SPLITS = {"validation": "val", "test": "test"}  # benchmark split -> Karpathy split name
# NoCaps image domains (the ``domain`` field of the official annotation) -> subset name
NOCAPS_DOMAINS = {"in-domain": "in", "near-domain": "near", "out-domain": "out"}


@dataclass(frozen=True)
class KarpathyRelease:
    """A Karpathy annotation file, read and hashed once (its splits and the COCO training tokens
    are all taken from the same parsed copy)."""

    path: Path
    sha256: str
    images: list[dict]  # the release's "images" entries


def annotation_file(catalog: Catalog, options: dict, dataset: str) -> Path:
    """The annotation file of benchmark ``dataset`` named by ``[evaluation.<dataset>]`` of the
    catalog: a Karpathy release (``dataset_file``) or the NoCaps validation annotation
    (``annotation_file``)."""
    if "dataset_file" in options:
        return catalog.find(
            options["annotations_key"],
            options["dataset_file"],
            scope=("coco", "mscoco") if dataset == "coco" else ("flickr",),
        )
    return catalog.find(options["annotations_key"], options["annotation_file"])


def read_karpathy(catalog: Catalog, options: dict, dataset: str) -> KarpathyRelease:
    """The Karpathy release of ``dataset`` named by ``[evaluation.<dataset>]`` of the catalog."""
    path = annotation_file(catalog, options, dataset)
    return KarpathyRelease(path, sha256_file(path), read_json(path)["images"])


def benchmark_image_row(
    image_id: str,
    file: ImageFile,
    root: Path,
    references: Sequence[str],
    *,
    split: str,
    namespace: str,
    key: str,
    version: str,
) -> dict:
    """One ``images.jsonl`` row of a benchmark image: the table row (no conditioning caption)
    and ``reference_mean_words`` of its references."""
    return {
        **image_record(
            image_id,
            file.path.relative_to(root).as_posix(),
            file.sha256,
            split=split,
            namespace=namespace,
            key=key,
            version=version,
            caption_row=-1,
            origin="benchmark",
        ),
        "reference_mean_words": mean_reference_words(references),
    }


def mean_reference_words(references: Sequence[str]) -> float:
    """Words per reference averaged over an image's references, with the word split of the metrics
    (``metrics.concepts.words``: lower-case alphabetic tokens, punctuation and digits dropped)."""
    return sum(len(words(reference)) for reference in references) / len(references)


@dataclass(frozen=True)
class BenchmarkSplit:
    dataset: str
    split: str
    # image table rows (image_id, path, sha256, split, source fields, reference_mean_words)
    image_rows: list[dict]
    references: dict[str, list[str]]  # image_id -> raw reference sentences
    metadata: dict
    subsets: dict[str, str] | None = None  # image_id -> subset (NoCaps: in, near, out)


def karpathy_split(
    catalog: Catalog, options: dict, dataset: str, split: str, release: KarpathyRelease
) -> BenchmarkSplit:
    """One complete Karpathy split; IDs keep the namespace of the cached features, so they align.

    The expected size is ``validation_images`` / ``test_images`` of ``[evaluation.<dataset>]`` in
    the catalog, so a split can never be truncated.
    """
    require(
        split in SPLITS,
        f"Unknown benchmark split {split}",
        repair="Use validation or test",
    )
    require(
        f"{split}_images" in options,
        f"The catalog gives no {split}_images for {dataset}",
        repair=f"Add {split}_images to [evaluation.{dataset}] of the dataset catalog",
    )
    expected = int(options[f"{split}_images"])
    annotation, source_split = release.path, SPLITS[split]
    selected = [row for row in release.images if row["split"] == source_split]
    require(
        len(selected) == expected,
        f"{annotation} has {len(selected)} {source_split} images, expected {expected}",
        repair="Use the complete Karpathy release",
    )
    images = catalog.images(options["pixels_key"])
    version, namespace = release.sha256, f"{dataset}-karpathy-author-release"
    rows, references = [], {}
    for source in selected:
        name = source["filename"]
        require(
            name in images, f"Benchmark image {name} is missing", repair="Prepare the image archive"
        )
        image_id = stable_source_id("image", namespace, name, version)
        references[image_id] = [sentence["raw"] for sentence in source["sentences"]]
        require(
            len(references[image_id]) >= 5,
            f"{name} has fewer than five references",
            repair="Use the complete Karpathy release",
        )
        rows.append(
            benchmark_image_row(
                image_id,
                images[name],
                catalog.root,
                references[image_id],
                split=split,
                namespace=namespace,
                key=name,
                version=version,
            )
        )
    metadata = {
        "dataset": dataset,
        "split": split,
        "namespace": namespace,
        "annotation": str(annotation),
        "annotation_sha256": version,
        "image_count": len(rows),
    }
    return BenchmarkSplit(dataset, split, rows, references, metadata)


def nocaps_split(catalog: Catalog, options: dict) -> BenchmarkSplit:
    """The NoCaps validation set, the split NoCaps is evaluated on: every image of the official
    annotation file with its references and its domain (``subsets``); the expected sizes come from
    the catalog."""
    path = annotation_file(catalog, options, "nocaps")
    version = sha256_file(path)
    annotation = read_json(path)
    expected = int(options[f"{benchmark_spec('nocaps').split}_images"])
    require(
        len(annotation["images"]) == expected,
        f"{path} has {len(annotation['images'])} images, expected {expected}",
        repair="Use the complete NoCaps validation annotation",
    )
    sentences: dict[int, list[str]] = {}
    for row in annotation["annotations"]:
        sentences.setdefault(int(row["image_id"]), []).append(row["caption"])
    images = catalog.images(options["pixels_key"])
    namespace = "nocaps-validation-official"
    rows, references, subsets = [], {}, {}
    for source in annotation["images"]:
        name = source["file_name"]
        require(name in images, f"NoCaps image {name} is missing", repair="Prepare nocaps_val")
        require(
            source["domain"] in NOCAPS_DOMAINS,
            f"NoCaps image {name} has the unknown domain {source['domain']!r}",
            repair="Use the official NoCaps validation annotation",
        )
        image_id = stable_source_id("image", namespace, name, version)
        references[image_id] = sentences.get(int(source["id"]), [])
        require(
            len(references[image_id]) == int(options["references_per_image"]),
            f"{name} has {len(references[image_id])} references",
            repair="Use the complete NoCaps validation annotation",
        )
        rows.append(
            benchmark_image_row(
                image_id,
                images[name],
                catalog.root,
                references[image_id],
                split="validation",
                namespace=namespace,
                key=name,
                version=version,
            )
        )
        subsets[image_id] = NOCAPS_DOMAINS[source["domain"]]
    metadata = {
        "dataset": "nocaps",
        "split": "validation",
        "namespace": namespace,
        "annotation": str(path),
        "annotation_sha256": version,
        "image_count": len(rows),
        "subset_counts": {
            name: sum(value == name for value in subsets.values())
            for name in NOCAPS_DOMAINS.values()
        },
    }
    return BenchmarkSplit("nocaps", "validation", rows, references, metadata, subsets)
