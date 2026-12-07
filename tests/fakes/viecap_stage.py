"""A tiny project for stage 05 of a ViECap profile on the CPU: the vocabulary files, the caption
table, the complete stages 01, 02 and 04 of a run tree, a toy GPT-2 tokenizer, a toy CLIP text
encoder and a tiny model, with the seams of ``stages.viecap_prepare`` and
``stages.benchmark_splits`` replaced.

12 captions (one SD picture each, the pool), 7 COCO and 5 Flickr30k test images, the arms
``sync`` and ``pcmnet`` (12 pairs each: a window of the budget is 3 steps at batch 4) and
``repair`` (12 own pairs and 3 pairs of renders, image rows 12-14).
"""

from __future__ import annotations

import dataclasses
import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.data.feature_store import FeatureStore
from caption_curation.data.pairs import Pairs
from caption_curation.models.viecap import ViecapModel
from caption_curation.stages import benchmark_splits, layout
from caption_curation.stages import viecap_prepare as prepare_module
from caption_curation.utils.io import write_json, write_jsonl
from fakes.fit import length_scorer
from fakes.vectors import features
from fakes.viecap_data import FakeNlp, PieceTokenizer
from fakes.viecap_fit import toy_config
from fakes.viecap_model import STOP_TOKENS, TINY, toy_decode

NOUNS = ("dog", "cat", "ball", "park")
TEXTS = [
    "a dog on a ball",
    "a cat in the park",
    "two dogs in a park",
    "a cat and a dog",
    "a ball",
    "a dog",
    "a park with a cat",
    "the cat on a ball",
    "a dog in a park",
    "a cat",
    "three balls",
    "a dog and a cat on a ball",
]
CAPTIONS, VALIDATION_IMAGES, EXTRA_IMAGES, RENDERS = len(TEXTS), 7, 5, 3
VGOI = {"dog": 1, "cat": 2, "ball": 3, "park": 4, "tree": 5}
COCO80 = ["dog", "cat", "ball"]
OBJECTS = ["ball", "cat", "dog", "park", "tree"]  # the Visual Genome objects of the filter
VOCABULARY_FILES = {
    "vieacp_release_vgcocooiobjects_v1_class2ind.json": VGOI,
    "vieacp_release_coco_categories.json": COCO80,
    "viecap_release_visual_genome_objects.json": OBJECTS,
}


def toy_tokenizer(snapshot_directory: Path | str | None = None) -> PieceTokenizer:
    """The ``Gpt2Tokenizer`` stand-in of the stage: GPT-2's pre-tokenization with ids 0-37 (the
    model of ``viecap_model`` has 40 ids; 7 and 38 end a caption)."""
    return PieceTokenizer(38, decode=toy_decode, stop_ids=STOP_TOKENS, identity="toy-tokenizer")


class ToyTextEncoder:
    """CLIP-like text vectors: the same text always gives the same row. ``calls`` counts texts."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += len(texts)
        rows = [
            np.random.default_rng(zlib.crc32(text.encode())).standard_normal(512) for text in texts
        ]
        return (3.0 * np.asarray(rows)).astype(np.float32)


@dataclass
class Tiny:
    """A tiny project: the root, its config and the replaced seams."""

    root: Path
    config: Config
    encoder: ToyTextEncoder
    opened: list[int]  # how often the text encoder was opened

    def context(self, method: str = "sync", stage_name: str = "training") -> RunContext:
        return RunContext(self.root, self.config, stage_name, method)


def write_vocabularies(root: Path) -> None:
    directory = root / "data/raw/viecap_vocabulary"
    directory.mkdir(parents=True)
    for name, content in VOCABULARY_FILES.items():
        (directory / name).write_text(json.dumps(content), encoding="utf-8")


def write_store(directory: Path, arrays: dict[str, np.ndarray]) -> None:
    """A feature store over ``arrays`` (each ``.npy`` is linked into the store directory)."""
    store = FeatureStore(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        file = directory.parent / f"{directory.name}-{name}.npy"
        np.save(file, array)
        store.add(name, file)
    store.save()


def complete(directory: Path) -> Path:
    write_json(directory / "receipt.json", {"status": "complete"})
    return directory


def write_run_tree(ctx: RunContext) -> None:
    """Stages 01, 02 and 04 (arm ``repair``) of the tiny run tree of ``ctx``."""
    prepare = complete(ctx.stage_directory("prepare"))
    write_jsonl(
        prepare / layout.TABLES / "captions.jsonl",
        [{"caption_id": f"c{row}", "text": text} for row, text in enumerate(TEXTS)],
    )
    features_assignment = complete(ctx.stage_directory("features_assignment"))
    write_store(features_assignment / layout.FEATURES, {"clip_global": features(CAPTIONS)[:]})
    for dataset, split_name, images in (  # the evaluated split of each benchmark of the profile
        ("coco", "test", VALIDATION_IMAGES),
        ("flickr30k", "test", EXTRA_IMAGES),
    ):
        split = prepare / layout.BENCHMARKS / dataset / split_name
        ids = [f"{dataset[0]}{index}" for index in range(images)]
        write_jsonl(
            split / "images.jsonl",
            [
                {"image_id": key, "path": f"{key}.jpg", "sha256": f"s{key}", "caption_row": None}
                for key in ids
            ],
        )
        write_json(split / "references.json", {key: ["a dog"] for key in ids})
        write_store(
            layout.split_features_dir(features_assignment, dataset, split_name),
            {
                "clip_patches": np.zeros((images, 2, 4), np.float16),
                "clip_global": features(images, seed=9 + images)[:],
            },
        )
    rows = np.arange(CAPTIONS)
    baseline = Pairs(
        rows.astype(np.int32),
        rows.astype(np.int64),
        np.zeros(CAPTIONS, np.int16),
        np.ones(CAPTIONS, np.float32),
        np.zeros(CAPTIONS, np.int8),
    )
    for method in ("sync", "pcmnet"):
        baseline.save(layout.method_dir(features_assignment, method) / "pairs.npz")
    arm = complete(ctx.stage_directory("pairing", "repair"))
    write_store(arm / layout.FEATURES, {"clip_global": features(RENDERS, seed=21)[:]})
    caption_row = np.sort(np.concatenate([rows, np.arange(RENDERS)])).astype(np.int32)
    image_row = np.concatenate([[row, CAPTIONS + row] if row < RENDERS else [row] for row in rows])
    count = len(caption_row)
    Pairs(
        caption_row,
        image_row.astype(np.int64),
        np.zeros(count, np.int16),
        np.ones(count, np.float32),
        (image_row >= CAPTIONS).astype(np.int8),
        np.where(image_row >= CAPTIONS, 2, 1).astype(np.int8),
    ).save(arm / "pairs.npz")


def tiny_config(**training: object) -> Config:
    """The tiny CPU configuration of ``viecap_fit.toy_config`` for a ViECap profile: batch 4, two
    windows of floor(12 / 4) = 3 steps, one seed, Flickr30k as the other benchmark decoded."""
    config = toy_config(windows=2, steps=3, batch=4, captioner="viecap", seeds=(1234,), **training)
    return dataclasses.replace(
        config,
        viecap=dataclasses.replace(config.viecap, model=TINY),
        evaluation=dataclasses.replace(config.evaluation, benchmarks=("coco", "flickr30k")),
    )


def build(root: Path, monkeypatch, *, config: Config | None = None) -> Tiny:
    """The tiny project under ``root`` with the tokenizer, the tagger, the text encoder, the model
    and the scorer of the stage replaced (nothing else is)."""
    config = config or tiny_config()
    write_vocabularies(root)
    snapshot = root / config.models.cache_directory
    snapshot = snapshot / "models--openai-community--gpt2/snapshots" / config.viecap.gpt2_revision
    snapshot.mkdir(parents=True)
    tiny = Tiny(root, config, ToyTextEncoder(), [])
    write_run_tree(tiny.context())

    def open_text_encoder(ctx: RunContext) -> ToyTextEncoder:
        tiny.opened.append(1)
        return tiny.encoder

    monkeypatch.setattr(prepare_module, "Gpt2Tokenizer", toy_tokenizer)
    monkeypatch.setattr(prepare_module, "open_text_encoder", open_text_encoder)
    monkeypatch.setattr(prepare_module, "load_tagger", lambda path: FakeNlp(NOUNS))
    monkeypatch.setattr(
        ViecapModel, "pretrained", classmethod(lambda cls, config, snapshot: cls(config))
    )
    monkeypatch.setattr(benchmark_splits, "prepare_references", lambda *a, **k: None)
    monkeypatch.setattr(benchmark_splits, "window_scorer", lambda split: length_scorer)
    return tiny
