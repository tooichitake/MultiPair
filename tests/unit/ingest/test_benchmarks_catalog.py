"""The Karpathy release read through the catalog."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from caption_curation.ingest.benchmarks import (
    karpathy_split,
    mean_reference_words,
    nocaps_split,
    read_karpathy,
)
from caption_curation.ingest.catalog import Catalog
from caption_curation.utils.integrity import IntegrityError, sha256_file


def karpathy_project(root: Path) -> Catalog:
    raw = root / "data/raw"
    (raw / "karpathy").mkdir(parents=True)
    (raw / "pixels").mkdir()
    images = []
    for index, split in enumerate(["val", "val", "test", "train"]):
        name = f"COCO_{index}.jpg"
        (raw / "pixels" / name).write_bytes(bytes([index]))
        sentences = [{"raw": f"sentence {k}"} for k in range(5)]
        images.append({"filename": name, "split": split, "sentences": sentences})
    (raw / "karpathy/dataset_coco.json").write_text(json.dumps({"images": images}))
    return Catalog(root)


OPTIONS = {
    "annotations_key": "karpathy",
    "dataset_file": "dataset_coco.json",
    "pixels_key": "pixels",
    "validation_images": 2,
    "test_images": 1,
}


def test_karpathy_splits_share_one_read_and_take_their_size_from_the_catalog(tmp_path) -> None:
    catalog = karpathy_project(tmp_path)
    release = read_karpathy(catalog, OPTIONS, "coco")
    assert release.sha256 == sha256_file(release.path)
    validation = karpathy_split(catalog, OPTIONS, "coco", "validation", release)
    test = karpathy_split(catalog, OPTIONS, "coco", "test", release)
    assert validation.metadata["image_count"] == 2 and test.metadata["image_count"] == 1
    assert "test_locked" not in test.metadata
    assert validation.metadata["annotation_sha256"] == release.sha256
    assert catalog.images("pixels") is catalog.images("pixels")  # the inventory is read once
    with pytest.raises(IntegrityError):
        karpathy_split(catalog, {**OPTIONS, "test_images": 5}, "coco", "test", release)
    missing = {key: value for key, value in OPTIONS.items() if key != "validation_images"}
    with pytest.raises(IntegrityError):
        karpathy_split(catalog, missing, "coco", "validation", release)


NOCAPS_OPTIONS = {
    "annotations_key": "nocaps",
    "annotation_file": "nocaps_val.json",
    "pixels_key": "nocaps_pixels",
    "validation_images": 6,  # the catalog's key for the size of the NoCaps evaluated split
    "references_per_image": 2,
}


def nocaps_project(root: Path) -> Catalog:
    raw = root / "data/raw"
    (raw / "nocaps").mkdir(parents=True)
    (raw / "nocaps_pixels").mkdir()
    domains = ("in-domain", "near-domain", "out-domain")
    images, annotations = [], []
    for number in range(6):
        name = f"{number:04d}.jpg"
        (raw / "nocaps_pixels" / name).write_bytes(bytes([number]))
        images.append({"id": number, "file_name": name, "domain": domains[number % 3]})
        annotations += [
            {"image_id": number, "id": 2 * number + k, "caption": f"c{k}"} for k in (0, 1)
        ]
    document = {"images": images, "annotations": annotations}
    (raw / "nocaps/nocaps_val.json").write_text(json.dumps(document))
    return Catalog(root)


def test_the_nocaps_split_is_its_validation_split_with_the_subsets_of_its_images(tmp_path) -> None:
    benchmark = nocaps_split(nocaps_project(tmp_path), NOCAPS_OPTIONS)
    assert benchmark.split == "validation" and benchmark.metadata["split"] == "validation"
    assert {row["split"] for row in benchmark.image_rows} == {"validation"}
    assert sorted(benchmark.subsets.values()) == ["in", "in", "near", "near", "out", "out"]
    assert benchmark.metadata["subset_counts"] == {"in": 2, "near": 2, "out": 2}
    # a complete population: nothing marks it locked or descriptive
    assert not {"test_locked", "descriptive_only", "source_split"} & set(benchmark.metadata)
    with pytest.raises(IntegrityError):  # the size comes from the catalog
        nocaps_split(nocaps_project(tmp_path / "again"), {**NOCAPS_OPTIONS, "validation_images": 7})


def test_reference_mean_words_counts_the_words_of_the_metrics_over_the_references() -> None:
    # lower-case alphabetic tokens: punctuation, digits and doubled spaces do not make words
    references = ["A dog runs.", "Two  dogs, 2 run!", "dog"]
    assert mean_reference_words(references) == pytest.approx((3 + 3 + 1) / 3)
    assert mean_reference_words(["it's a dog"]) == 4  # the apostrophe splits "it's"


def test_every_benchmark_image_row_carries_the_mean_words_of_its_references(tmp_path) -> None:
    catalog = karpathy_project(tmp_path / "karpathy")
    release = read_karpathy(catalog, OPTIONS, "coco")
    for split in ("validation", "test"):
        benchmark = karpathy_split(catalog, OPTIONS, "coco", split, release)
        for row in benchmark.image_rows:
            references = benchmark.references[row["image_id"]]
            assert row["reference_mean_words"] == mean_reference_words(references) == 1.0
    benchmark = nocaps_split(nocaps_project(tmp_path / "nocaps"), NOCAPS_OPTIONS)
    assert [row["reference_mean_words"] for row in benchmark.image_rows] == [1.0] * 6
