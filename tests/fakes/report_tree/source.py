"""Stages 01 to 03 and the baselines of stage 02 of the synthetic run tree."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from caption_curation.benchmarks import benchmark_spec
from caption_curation.stages import layout
from fakes import report_paths as paths
from fakes import report_pictures
from fakes.report_records import (
    CAPTIONS,
    IMAGES,
    PILOT,
    SourceSpec,
    savez,
    stats,
    write_csv,
    write_json,
    write_jsonl,
)


def write_prepare(root: Path, run: Path, spec: SourceSpec) -> None:
    """The summary of the prepared benchmarks and the image table of each evaluated split."""
    prepare = paths.stage(run, "prepare")
    summary: dict = {}
    for name in spec.benchmarks:
        split = "validation" if name == "nocaps" else "test"
        entry = {"image_count": IMAGES}
        if name == "nocaps":
            entry["subset_counts"] = {"in": 3, "near": 6, "out": 3}
        summary[name] = {split: entry}
        rows = [
            {"image_id": f"{name}{index}", "reference_mean_words": 6.0 + index % 5}
            for index in range(IMAGES)
        ]
        if spec.pictures and name == "coco":
            ids = [row["image_id"] for row in rows]
            rows = report_pictures.split_rows(root, run, name, split, ids)
            report_pictures.write_validation(root, run)
        write_jsonl(prepare / layout.BENCHMARKS / name / split / "images.jsonl", rows)
        if benchmark_spec(name).loader == "karpathy":
            write_karpathy_metadata(root, prepare / layout.BENCHMARKS / name / split, name, split)
    write_json(prepare / "summary.json", {"benchmarks": summary})


PHOTO_CAPTIONS = 5  # the captions of one photograph of the synthetic Karpathy release
UNMATCHED = 11  # every eleventh caption of the source is no sentence of the release


def karpathy_release(name: str) -> dict:
    """The synthetic Karpathy release of a benchmark: the captions of the source (but every
    ``UNMATCHED``-th) as sentences of the training photographs, ``PHOTO_CAPTIONS`` to a photograph
    and capitalised with a final period, and the test images (whose sentences are not captions)."""
    photos: dict[int, list[str]] = {}
    for row in range(CAPTIONS):
        if row % UNMATCHED != UNMATCHED - 1:
            text = report_pictures.caption_text(row)
            photos.setdefault(row // PHOTO_CAPTIONS, []).append(text.capitalize() + ".")
    key = "cocoid" if name == "coco" else "imgid"
    images = [
        {
            key: photo,
            "imgid": photo,
            "split": ("train", "restval")[photo % 2],
            "sentences": [{"raw": text} for text in texts],
        }
        for photo, texts in photos.items()
    ]
    images += [
        {key: 10_000 + i, "imgid": 10_000 + i, "split": "test", "sentences": [{"raw": "a test"}]}
        for i in range(IMAGES)
    ]
    return {"images": images}


def write_karpathy_metadata(root: Path, directory: Path, name: str, split: str) -> None:
    """``metadata.json`` of a Karpathy benchmark split, naming the release file (written once)."""
    release = root / f"data/raw/coco_karpathy/dataset_{name}.json"
    if not release.is_file():
        write_json(release, karpathy_release(name))
    write_json(
        directory / "metadata.json",
        {
            "images": {
                "count": IMAGES,
                "dataset": name,
                "split": split,
                "annotation": release.as_posix(),
                "annotation_sha256": hashlib.sha256(release.read_bytes()).hexdigest(),
                "image_count": IMAGES,
            }
        },
    )


def write_selection(run: Path) -> None:
    """The summary of the selector and the render report of its pilot."""
    selection = paths.stage(run, "selection")
    write_json(
        selection / "summary.json",
        {"features": {"columns": 101}, "pilot": {"size": PILOT}, "model": {"loo_r2": 0.58}},
    )
    write_json(selection / layout.PILOT / "renders.json", ensure(drawn=0))


def ensure(drawn: int) -> dict:
    """The report of a render ensure that drew ``drawn`` pictures."""
    reused = drawn == 0
    return {
        "requested": 10,
        "covered": 10 - drawn,
        "drawn": drawn,
        "failed": [],
        "chunks": [],
        "seconds": 2.0,
        "device": "none" if reused else "GPU",
        "images_per_second": None if reused else drawn / 2.0,
        "verified_pictures": 10,
    }


def exposure_rows(pairs_per_caption: tuple[int, ...]) -> list[dict]:
    """The rows of an exposure table: ten captions at each number of pictures per caption."""
    kept = len(pairs_per_caption) * 10
    samples = sum(pairs_per_caption) * 10
    return [
        {
            "pictures_per_caption": k,
            "captions": 10,
            "share_of_kept_captions": 10 / kept,
            "samples": 10 * k,
            "share_of_samples": 10 * k / samples,
            "long_caption_min_words": 11,
            "long_captions": 2 + k,
            "share_long_captions": (2 + k) / 10,
        }
        for k in pairs_per_caption
    ]


def write_baseline(run: Path, arm: str, source: str) -> None:
    """The data-side metrics of a baseline of stage 02 (its row joins the shared exposure table)."""
    directory = paths.stage(run, "features_assignment") / layout.METRICS
    made = stats(arm, source)
    histogram = made.pop("histogram")
    write_json(directory / f"{arm}.json", {"method": arm, "summary": made})
    savez(directory / f"{arm}.npz", reuse_histogram=histogram)
    rows = [{"method": arm} | row for row in exposure_rows((1,))]
    path = directory / "exposure.csv"
    if path.exists():
        rows = list(csv.DictReader(path.open())) + rows
    write_csv(path, rows)
