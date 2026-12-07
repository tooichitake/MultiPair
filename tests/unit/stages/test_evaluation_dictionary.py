"""The data dictionary of stage 06 (evaluation) describes what the stage writes.

The test produces the real files of the stage with the real writers (fakes only for the models and
the metric tools that need Java or a GPU) and compares the tree with the dictionary (see
``fakes.dictionaries``).
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.evaluation import scoring as evaluation_scoring
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.metrics.coco import SPICE_CATEGORIES, SPICE_FIELDS, CaptionScores
from caption_curation.metrics.concepts import TrainingVocabulary
from caption_curation.stages import evaluation as evaluation_stage
from caption_curation.stages.dictionaries import (
    EVALUATION_ARM_DICTIONARY,
)
from caption_curation.utils.io import read_json
from fakes import fits
from fakes.dictionaries import (
    DICTIONARY,
    check_fields,
    check_files,
    check_sections,
    tree,
)
from fakes.figures import draw_small_figures
from fakes.fits import DOMAIN_IMAGES, IMAGES, fake_corpus_scores

OFFICIAL = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")

# --------------------------------------------------------------------------------------------------
# Stage 06: the readings of the arms
# --------------------------------------------------------------------------------------------------

SHIFT = {"sync": 0.0, "flow": 0.03, "repair_random": 0.08}
SUBJECTS = ("man", "woman", "dog", "cat", "horse", "table", "plate", "umbrella", "couch", "bus")


def captions_of(image: str, count: int = 5) -> list[str]:
    seed = zlib.crc32(image.encode())
    return [
        f"a {SUBJECTS[(seed + k) % 10]} near a {SUBJECTS[(seed // 7 + 3 * k) % 10]}"
        for k in range(count)
    ]


def fake_scores(ids, shift: float, seed: int) -> CaptionScores:
    rng = np.random.default_rng(seed)
    per_image = {name: rng.uniform(0.1, 1.2, len(ids)) + shift for name in OFFICIAL}
    details = {
        category: {field: rng.uniform(0.1, 1.0, len(ids)) for field in SPICE_FIELDS}
        for category in SPICE_CATEGORIES
    }
    corpus = {name: float(values.mean()) for name, values in per_image.items()}
    return CaptionScores(list(ids), corpus, per_image, details)


class FakeResources:
    """What ``extended_metrics`` reads from the shared resources."""

    training_vocabulary = TrainingVocabulary.from_texts(
        [caption for image in IMAGES for caption in captions_of(image)]
    )
    category_share: ClassVar[dict[str, float]] = {"dog": 0.05, "cat": 0.02, "horse": 0.004}

    @staticmethod
    def encode_text(texts):
        rng = np.random.default_rng(len(texts))
        return rng.standard_normal((len(texts), 8))

    def release(self) -> None:
        pass


class FakeStore:
    def __init__(self, count: int) -> None:
        features = np.random.default_rng(count).standard_normal((count, 8)).astype(np.float32)
        self.features = features / np.linalg.norm(features, axis=1, keepdims=True)

    def __getitem__(self, name: str):
        return self.features


class FakeSplits(dict):
    def __missing__(self, domain: str) -> EvalSplit:
        ids = DOMAIN_IMAGES[domain]
        references = {image: captions_of(image) for image in ids}
        split = self[domain] = EvalSplit(domain, ids, references, None, FakeStore(len(ids)))
        return split


@pytest.fixture
def staged(monkeypatch):
    """Stage 06 without Java or models: the official metrics and the splits are fakes (the CIDEr
    is the one the fit stored, the other metrics and the SPICE tuples are random); the extended
    metrics, the report and every writer are the real ones."""
    draw_small_figures(monkeypatch)  # the dictionary lists file names, not pixels

    def score_captions(predictions, references, *, metrics, corpus):
        arm = next(iter(predictions.values())).split()[0]
        scores = fake_scores(list(predictions), SHIFT[arm], seed=zlib.crc32(arm.encode()) % 1000)
        stored = fake_corpus_scores(predictions, ("CIDEr",))
        scores.corpus["CIDEr"], scores.per_image["CIDEr"] = (
            stored.corpus["CIDEr"],
            stored.per_image["CIDEr"],
        )
        return scores

    monkeypatch.setattr(evaluation_stage, "image_count", lambda ctx, method: 100_000)
    monkeypatch.setattr(evaluation_stage, "eval_resources", lambda ctx: FakeResources())
    monkeypatch.setattr(evaluation_stage, "EvalSplits", lambda ctx: FakeSplits())
    monkeypatch.setattr(evaluation_scoring, "score_captions", score_captions)


def arm_ctx(root: Path, method: str) -> RunContext:
    """The shared COCO + Flickr30k + NoCaps context with the full metric list."""
    return fits.arm_ctx(root, method, metrics=Config().evaluation.metrics)


def test_the_evaluation_dictionaries_describe_the_files_of_the_arms(tmp_path, staged):
    contexts = {arm: arm_ctx(tmp_path, arm) for arm in fits.PROFILE_ARMS}
    for arm, ctx in contexts.items():
        fits.write_fit(ctx, arm, 1234, cider={"coco": (0.6, 0.5), "flickr30k": (0.3, 0.4)})
        summary = evaluation_stage.run(ctx)

    for ctx in contexts.values():
        assert read_json(ctx.output / DICTIONARY) == EVALUATION_ARM_DICTIONARY
        matches = check_files(ctx.output, EVALUATION_ARM_DICTIONARY)
        # every arm is read on COCO, Flickr30k, NoCaps and its subsets
        domains = {name.split("/")[1] for name in tree(ctx.output) if name.startswith("seed_")}
        assert domains == set(DOMAIN_IMAGES)
        checked = check_sections(
            ctx.output,
            EVALUATION_ARM_DICTIONARY,
            matches,
            exhaustive=(
                "summary.json",
                "selection.json",
                "selection.csv",
                "windows.csv",
                "readings.csv",
                "seed_<seed>/<domain>/window.json",
                "review/review.json",
                "seed_<seed>/<domain>/scores/corpus.json",
                "seed_<seed>/<domain>/scores/per_image.npz",
                "seed_<seed>/<domain>/scores/images/part-<NNNNNN>.jsonl",
                "seed_<seed>/<domain>/scores/images/part.rows.json",
                "seed_<seed>/<domain>/extended_per_image.npz",
                "seed_<seed>/<domain>/extended_lists.jsonl",
                "seed_<seed>/<domain>/extended.json",
            ),
        )
        assert checked >= 10
        # the nested fields of the summary
        written = read_json(ctx.output / "summary.json")
        check_fields(written["review"], {"fits": ""}, "review")
        check_fields(written["readings"], {"rows, metrics": ""}, "readings")
        extended = read_json(next(iter(ctx.output.glob("seed_*/coco/extended.json"))))
        assert set(extended) == set(EVALUATION_ARM_DICTIONARY["seed_<seed>/<domain>/extended.json"])
        # the bands come from the training share the resources give (dog 5 %, cat 2 %, horse 0.4 %)
        bands = {band["band"]: band for band in extended["chair"]["recall_by_band"]}
        assert "horse" in bands[0]["categories"] and "cat" in bands[1]["categories"]
        assert "dog" in bands[2]["categories"] and "dog" not in bands[0]["categories"]
        for family, fields in EVALUATION_ARM_DICTIONARY[
            "seed_<seed>/<domain>/extended.json"
        ].items():
            check_fields(extended[family], fields, family, exhaustive=True)

    assert summary["arm"] == "repair_random"
