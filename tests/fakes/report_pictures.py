"""The records and picture files the example figures read, for the synthetic study of the report
tests (``fakes.report_tree``): the stage-01 tables of captions and pictures, the benchmark's test
and validation splits with their pictures, the pairs, render sets, render gains and render bank of
every arm that pairs, the pairs of SynC, and the predictions, ``window.json`` and CHAIR lists of
the fits.

The picks are not written here: the figures draw them from these records. The numbers are made up
but consistent (a render is listed once, its file hashes to its record, a CHAIR list is what the
real metric says of the caption). Picture files are tiny random JPEGs, different for every row, so
a figure that shows the picture of another row shows other bytes. The render sets are in no
order (so a caption row is never its render's position), the most reused picture of SynC is
unique, and the teaser caption has an own render, no own pool picture kept and three pictures of
other captions."""

from __future__ import annotations

import hashlib
import io
import json
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from caption_curation.metrics.concepts import mentioned_objects
from caption_curation.metrics.objects import reference_object_counts
from caption_curation.pairing.construction import ARGMAX, ONE_IMAGE
from caption_curation.recipes import PairingRecipe
from caption_curation.registry import MAIN_METHOD
from caption_curation.report.paper_layout import CONTROLS
from caption_curation.stages import layout
from fakes import report_paths as paths
from fakes.report_records import (
    CAPTIONS,
    IMAGES,
    bank_directory,
    level,
    savez,
    seed_of,
    write_json,
    write_jsonl,
)

TEASER_ROW = 17
REUSED_ROW = 77  # the pool picture SynC pairs with every ninth caption
TEST = "coco"  # the benchmark the caption figures draw from
SENTENCES = (
    "a dog next to a bus",
    "a man and a woman at a table",
    "two cats on a couch near a clock",
    "a bus parked beside another bus",
    "a bike leaning on a fence",
    "a person holding an umbrella",
    "a laptop and a keyboard on a desk",
    "a horse in a field",
)
MARKED = "a mouse and a cup beside a bus"  # at least one thing no reference mentions
SIZE = {"pool": (12, 16), "render": (16, 16), "test": (24, 16)}  # width, height of a picture


@cache
def jpeg_bytes(label: str, row: int) -> bytes:
    width, height = SIZE[label.split(":")[0]]
    pixels = seed_of("picture", label, row).integers(0, 256, (height, width, 3), dtype=np.uint8)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=95)
    return stream.getvalue()


def write_picture(path: Path, label: str, row: int) -> str:
    """Write a picture file (once: arms share their renders); its SHA-256."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg_bytes(label, row))
    return hashlib.sha256(jpeg_bytes(label, row)).hexdigest()


def caption_text(row: int) -> str:
    return f"{SENTENCES[row % len(SENTENCES)]} in scene {row}"


# The test images the selected figure names, each with the word that picks its reference and
# whether it is a failure case: image 4 takes the first reference with "umbrella" (its second),
# image 9 is the failure.
SELECTED = ((4, "umbrella", False), (0, None, False), (9, None, True))
# The margin the named test images register: image 0 is scored alike by every arm (a margin of
# 0), images 4 and 9 by NAMED_MARGIN apart (``report_tree.fits``).
NAMED_MARGIN_POINTS = 0
SELECTED_IMAGES = tuple(index for index, _, _ in SELECTED)


def examples_document(count: int = 3) -> dict:
    """``examples.json`` for the synthetic study: the six figures of the paper with smaller
    counts (the study has twelve test images)."""
    caption_filters = {
        "benchmark": TEST,
        "split": "test",
        "fit_seed": 1235,
        "arms": ["sync", "repair"],
        "unsupported_words": "chair__hallucinated",
    }
    return {
        "schema": "examples-v1",
        "figures": {
            "teaser": {
                "reason": "one caption the pool picture serves badly",
                "ids": [{"caption_row": TEASER_ROW, "reason": "its own render is kept"}],
            },
            "qualitative_captions": {
                "reason": "random test images",
                "rule": {"seed": 0, "count": count, "filters": caption_filters},
            },
            "qualitative_selected": {
                "reason": "test images picked by eye",
                "ids": [
                    {"image_id": f"coco{index}", "reason": f"picked: test image {index}"}
                    | ({"reference_word": word} if word else {})
                    | ({"failure": True} if failure else {})
                    for index, word, failure in SELECTED
                ],
                "filters": caption_filters | {"cider_margin": NAMED_MARGIN_POINTS},
            },
            "qualitative_training_pairs": {
                "reason": "random captions with an own and a related picture",
                "rule": {
                    "seed": 0,
                    "count": count,
                    "filters": {"arm": "repair", "captions": "with an own and a related picture"},
                },
            },
            "qualitative_training_pairs_sources": {
                "reason": "random captions with an own and a related picture in every source",
                "rule": {
                    "seed": 1,
                    "count": 2,
                    "filters": {
                        "arm": "repair",
                        "captions": "with an own and a related picture",
                        "sources": ["coco", "flickr30k", "cc3m", "ss1m"],
                    },
                },
            },
            "qualitative_rerendered": {
                "reason": "random re-rendered captions",
                "rule": {
                    "seed": 0,
                    "count": count,
                    "filters": {"arm": "repair", "captions": "in the render set"},
                },
            },
        },
    }


# ---- stage 01 --------------------------------------------------------------------------------


def write_captions(run: Path) -> None:
    """``tables/captions.jsonl``: the captions of the source."""
    write_jsonl(
        paths.stage(run, "prepare") / layout.TABLES / "captions.jsonl",
        [{"caption_id": f"caption:{row}", "text": caption_text(row)} for row in range(CAPTIONS)],
    )


def write_tables(root: Path, run: Path, source: str) -> None:
    """``tables/captions.jsonl`` and ``tables/images.jsonl``: one pool picture per caption."""
    write_captions(run)
    images = []
    for row in range(CAPTIONS):
        path = f"data/raw/pool_{source}/{row:06d}.jpg"
        images.append(
            {
                "image_id": f"image:{row}",
                "path": path,
                "sha256": write_picture(root / path, "pool", row),
                "caption_row": row,
            }
        )
    write_jsonl(paths.stage(run, "prepare") / layout.TABLES / "images.jsonl", images)


def references(split: str, index: int) -> list[str]:
    return [SENTENCES[(index * 3 + shift + (split == "validation")) % 8] for shift in range(5)]


def split_rows(root: Path, run: Path, benchmark: str, split: str, ids: list[str]) -> list[dict]:
    """The image table of a benchmark split (with the pictures it names) and its references."""
    rows = []
    for index, image_id in enumerate(ids):
        path = f"data/raw/{benchmark}_{split}/{image_id}.jpg"
        rows.append(
            {
                "image_id": image_id,
                "path": path,
                "sha256": write_picture(root / path, f"test:{split}", index),
                "reference_mean_words": 6.0 + index % 5,
            }
        )
    directory = paths.stage(run, "prepare") / layout.BENCHMARKS / benchmark / split
    write_json(
        directory / "references.json",
        {row["image_id"]: references(split, i) for i, row in enumerate(rows)},
    )
    return rows


def validation_ids() -> list[str]:
    return [f"{TEST}-val{index}" for index in range(IMAGES)]


def write_validation(root: Path, run: Path) -> None:
    """The own benchmark's validation split: other images, other pictures, never drawn from."""
    rows = split_rows(root, run, TEST, "validation", validation_ids())
    write_jsonl(
        paths.stage(run, "prepare") / layout.BENCHMARKS / TEST / "validation" / "images.jsonl", rows
    )


# ---- stage 02 and 04 ---------------------------------------------------------------------------

KEPT = [row for row in range(CAPTIONS) if row % 7 != 6]


def render_set(arm: str, share: float | None) -> np.ndarray:
    """The caption rows an arm renders, in no order; the teaser caption is always among them. The
    control arms render the main arm's set (they change the pairing only)."""
    count = round((share or 0.0) * CAPTIONS)
    order = seed_of("renders", MAIN_METHOD if arm in CONTROLS else arm).permutation(CAPTIONS)
    order = np.concatenate([[TEASER_ROW], order[order != TEASER_ROW]])
    return order[:count].astype(np.int64)


def picture_rows(rows: np.ndarray) -> dict[int, int]:
    return {int(row): position for position, row in enumerate(rows)}


def pairs_of(arm: str, recipe: PairingRecipe, rendered: np.ndarray) -> dict[str, np.ndarray]:
    """The pairs of an arm of the own-plus construction: an own picture for two captions in three
    (the render of the caption when it has one, its pool picture for every fourth), the recipe's
    pictures of other captions (three, fewer for a control) for every kept caption."""
    position = picture_rows(rendered)
    columns: dict[str, list] = {key: [] for key in ("caption_row", "image_row", "rank", "role")}

    def add(caption: int, image_row: int, rank: int, role: int) -> None:
        columns["caption_row"].append(caption)
        columns["image_row"].append(image_row)
        columns["rank"].append(rank)
        columns["role"].append(role)

    for caption in KEPT:
        if caption % 3:
            if caption in position:
                add(caption, CAPTIONS + position[caption], caption % 5, 1)
            if caption not in position or caption % 4 == 0:
                add(caption, caption, 10 + caption % 3, 1)
        for number in range(1, recipe.other_pictures + 1):  # one flow per picture of another
            other = (caption + 11 * number + 5) % CAPTIONS
            shown = CAPTIONS + position[other] if other in position and number % 2 else other
            add(caption, shown, 6 + 3 * number, 2)
    pairs = {
        "caption_row": np.array(columns["caption_row"], dtype=np.int32),
        "image_row": np.array(columns["image_row"], dtype=np.int64),
        "rank": np.array(columns["rank"], dtype=np.int16),
        "role": np.array(columns["role"], dtype=np.int8),
    }
    pairs["score"] = (0.8 + level(arm, "score") / 10 + 0 * pairs["rank"]).astype(np.float32)
    pairs["origin"] = (pairs["image_row"] >= CAPTIONS).astype(np.int8)
    if recipe.construction == ARGMAX:
        del pairs["role"]
    if recipe.construction == ONE_IMAGE:  # the first pair of each caption (an own pair if any)
        _, first = np.unique(pairs["caption_row"], return_index=True)
        pairs = {name: column[first] for name, column in pairs.items()}
    return pairs


def write_sync_pairs(run: Path, arm: str) -> None:
    """SynC's pairs: one picture per kept caption, the pool picture of the caption except for
    every ninth, which share the picture ``REUSED_ROW``."""
    caption = np.array(KEPT, dtype=np.int32)
    image = np.where(caption % 9 == 0, REUSED_ROW, caption).astype(np.int64)
    savez(
        layout.method_dir(paths.stage(run, "features_assignment"), arm) / "pairs.npz",
        caption_row=caption,
        image_row=image,
        rank=(caption % 4).astype(np.int16),
        score=np.full(len(caption), 0.9, dtype=np.float32),
        origin=np.zeros(len(caption), dtype=np.int8),
    )


def write_arm_pictures(root: Path, run: Path, source: str, arm: str, recipe: PairingRecipe) -> None:
    """The pairs, the render set (with the render files of the bank) and the render gain of an arm
    that pairs (its ``summary.json`` names the bank, ``report_tree.write_pairing``)."""
    rendered = render_set(arm, recipe.selection.share if recipe.renders else None)
    directory = paths.arm_directory(run, "pairing", arm)
    savez(directory / "pairs.npz", **pairs_of(arm, recipe, rendered))
    bank = bank_directory(source, recipe.renderer)
    hashes = []
    for row in rendered:
        name = f"{bank}/images/{int(row) // 10000:03d}/{int(row):06d}.jpg"
        hashes.append(write_picture(root / name, f"render:{recipe.renderer}", int(row)))
    savez(
        directory / layout.RENDER_ROWS,
        caption_row=rendered,
        image_row=CAPTIONS + np.arange(len(rendered), dtype=np.int64),
        image_id=np.array([f"image:render{row}" for row in rendered], dtype="<U32"),
        sha256=np.array(hashes, dtype="<U64"),
    )
    if len(rendered):
        sd = np.array([0.1 + level("sd", row) / 10 for row in rendered], dtype=np.float32)
        render = np.array([0.2 + level("render", row) / 10 for row in rendered], dtype=np.float32)
        savez(
            directory / layout.METRICS / "render_gain.npz",
            caption_row=rendered,
            fit_sd=sd,
            fit_render=render,
            gain=render - sd,
        )


# ---- stage 05 and 06 ---------------------------------------------------------------------------


def predictions(arm: str, seed: int, image_ids: list[str]) -> list[str]:
    """What a fit says about the images of the test split at its chosen window: a caption of the
    sentences, one in three the sentence with a mouse and a cup in it (which no reference says)."""
    return [
        MARKED
        if level(arm, seed, "mark", index) < 0.3
        else SENTENCES[int(level(arm, seed, "caption", index) * 8)]
        for index, _ in enumerate(image_ids)
    ]


def write_window(
    root: Path, run: Path, captioner: str, arm: str, seed: int, window: int, step: int
) -> None:
    """The predictions of a fit at its chosen window on the test split, ``window.json`` of the
    reading and the CHAIR lists of the extended record."""
    ids = [f"{TEST}{index}" for index in range(IMAGES)]
    captions = predictions(arm, seed, ids)
    training = layout.window_benchmark_dir(
        paths.arm_directory(run, "training", arm, captioner) / f"seed_{seed}", window, TEST
    )
    path = training / "predictions.jsonl"
    write_jsonl(path, [{"image_id": i, "caption": c} for i, c in zip(ids, captions, strict=True)])
    reading = layout.reading_dir(paths.arm_directory(run, "evaluation", arm, captioner), seed, TEST)
    write_json(
        reading / "window.json",
        {
            "benchmark": TEST,
            "domain": TEST,
            "window": window,
            "step": step,
            "predictions": path.relative_to(root).as_posix(),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
    counts = reference_object_counts([references("test", i) for i in range(IMAGES)])
    lists = []
    for image_id, caption, found in zip(ids, captions, counts, strict=True):
        mentioned = mentioned_objects(caption)
        lists.append(
            {
                "image_id": image_id,
                "chair__mentioned": sorted(mentioned),
                "chair__hallucinated": sorted(mentioned - set(found)),
                "chair__reference": sorted(found),
                "chair__reference_counts": found,
            }
        )
    reading.mkdir(parents=True, exist_ok=True)
    (reading / "extended_lists.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in lists), encoding="utf-8"
    )
