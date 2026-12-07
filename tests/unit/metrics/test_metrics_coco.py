"""COCO metric wrapper tests. The Java tokenizer is replaced by a whitespace tokenizer except in the
``slow`` test, which runs the real PTB tokenizer, METEOR and SPICE on three captions."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from caption_curation.metrics import coco
from caption_curation.utils.integrity import IntegrityError

REFERENCES = {
    "img1": ["A dog runs on the grass.", "a brown dog running", "dog on a lawn"],
    "img2": ["Two cats sleep on a red couch", "cats on a sofa", "two cats napping"],
    "img3": ["a man rides a bike", "A cyclist on a road", "man riding a bicycle on the road"],
}
PREDICTIONS = {"img3": "a man riding a bike", "img1": "a dog on the grass", "img2": "a cat"}


def fake_tokenize(captions):
    return {
        key: [" ".join(re.findall(r"[a-z0-9]+", text.lower())) for text in texts]
        for key, texts in captions.items()
    }


@pytest.fixture
def no_java(monkeypatch):
    calls = []

    def tokenize(captions):
        calls.append(len(captions))
        return fake_tokenize(captions)

    monkeypatch.setattr(coco, "ptb_tokenize", tokenize)
    return calls


def official(metric, predictions, references):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts = fake_tokenize({key: references[key] for key in predictions})
    res = fake_tokenize({key: [predictions[key]] for key in predictions})
    scorer = {"CIDEr": Cider(), "ROUGE_L": Rouge(), "Bleu": Bleu(4)}[metric]
    if metric == "Bleu":
        return scorer.compute_score(gts, res, verbose=0)
    return scorer.compute_score(gts, res)


def test_python_metrics_equal_pycocoevalcap(no_java, tmp_path):
    scores = coco.score_captions(
        PREDICTIONS,
        REFERENCES,
        metrics=("Bleu_1", "Bleu_4", "ROUGE_L", "CIDEr"),
        cache_directory=tmp_path,
    )
    assert scores.image_ids == ["img3", "img1", "img2"]
    cider, cider_each = official("CIDEr", PREDICTIONS, REFERENCES)
    assert scores.corpus["CIDEr"] == cider
    assert scores.per_image["CIDEr"].tolist() == list(cider_each)
    rouge, rouge_each = official("ROUGE_L", PREDICTIONS, REFERENCES)
    assert scores.corpus["ROUGE_L"] == rouge
    assert scores.per_image["ROUGE_L"].tolist() == list(rouge_each)
    bleu, bleu_each = official("Bleu", PREDICTIONS, REFERENCES)
    assert scores.corpus["Bleu_1"] == bleu[0]
    assert scores.corpus["Bleu_4"] == bleu[3]
    assert scores.per_image["Bleu_4"].tolist() == list(bleu_each[3])
    assert list(scores.corpus) == ["Bleu_1", "Bleu_4", "ROUGE_L", "CIDEr"]
    assert scores.points()["CIDEr"] == pytest.approx(100 * cider)


def test_reference_cache_is_reused_and_order_independent(no_java, tmp_path):
    first = coco.prepare_references(REFERENCES, cache_directory=tmp_path)
    assert not first.cache["reused"]
    reordered = {key: REFERENCES[key] for key in reversed(list(REFERENCES))}
    second = coco.prepare_references(reordered, cache_directory=tmp_path)
    assert second.cache["reused"] and second.key == first.key
    assert second.tokens == first.tokens
    assert no_java == [3]  # only the first preparation tokenized
    assert second.document_frequency == coco.cider_document_frequency(first.tokens)
    changed = {**REFERENCES, "img1": ["another reference", "and one more"]}
    assert coco.reference_key(changed) != first.key


def test_damaged_cache_is_an_integrity_error(no_java, tmp_path):
    corpus = coco.prepare_references(REFERENCES, cache_directory=tmp_path)
    path = tmp_path / corpus.key / "references.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(IntegrityError):
        coco.prepare_references(REFERENCES, cache_directory=tmp_path)


def test_prepared_corpus_scores_like_a_fresh_call(no_java):
    corpus = coco.prepare_references(REFERENCES)
    with_corpus = coco.score_captions(PREDICTIONS, REFERENCES, metrics=("CIDEr",), corpus=corpus)
    fresh = coco.score_captions(PREDICTIONS, REFERENCES, metrics=("CIDEr",))
    assert with_corpus.per_image["CIDEr"].tolist() == fresh.per_image["CIDEr"].tolist()
    other = {**REFERENCES, "img2": ["a cat"]}
    with pytest.raises(ValueError):
        coco.score_captions(PREDICTIONS, other, metrics=("CIDEr",), corpus=corpus)


def test_input_validation(no_java):
    with pytest.raises(ValueError):
        coco.score_captions({"img1": "x"}, {"img1": ["y"]}, metrics=("CIDEr",))
    with pytest.raises(ValueError):
        coco.score_captions({"img1": "x", "img2": "y"}, REFERENCES, metrics=("CIDEr",))
    with pytest.raises(ValueError):
        coco.score_captions(PREDICTIONS, REFERENCES, metrics=("BLEU",))
    with pytest.raises(ValueError):
        coco.prepare_references({"a": ["x"], "b": [""]})


def test_spice_rows_are_mapped_back_to_input_order(no_java, monkeypatch):
    class FakeSpice:
        def compute_score(self, gts, res):
            ordered = sorted(gts)
            scores = []
            for number, _ in enumerate(ordered):
                score = {
                    category: {
                        "pr": 0.5,
                        "re": float("nan") if category == "Size" else 0.25,
                        "f": 0.1 * (number + 1),
                        "tp": 1.0,
                        "fp": float(number),
                        "fn": 2.0,
                        "numImages": 1.0,
                    }
                    for category in coco.SPICE_CATEGORIES
                }
                scores.append(score)
            return float(np.mean([row["All"]["f"] for row in scores])), scores

    import pycocoevalcap.spice.spice as spice_module

    monkeypatch.setattr(coco, "spice_ready", lambda: None)
    monkeypatch.setattr(spice_module, "Spice", FakeSpice)
    scores = coco.score_captions(PREDICTIONS, REFERENCES, metrics=("SPICE",))
    # Sorted order is img1, img2, img3 -> f = 0.1, 0.2, 0.3; input order is img3, img1, img2.
    assert scores.per_image["SPICE"] == pytest.approx([0.3, 0.1, 0.2])
    assert scores.spice_details["Object"]["fp"].tolist() == [2.0, 0.0, 1.0]
    assert np.isnan(scores.spice_details["Size"]["re"]).all()
    record = next(scores.records())
    assert record["image_id"] == "img3"
    assert record["SPICE_details"]["Size"]["re"] is None
    micro = scores.spice_micro()
    assert micro["Object"]["precision"] == pytest.approx(3 / 6)
    assert micro["Object"]["recall"] == pytest.approx(3 / 9)
    columns = scores.arrays()
    assert "spice_Object_tp" in columns and "SPICE" in columns


def test_spice_micro_handles_empty_categories():
    details = {"Color": {"tp": np.zeros(2), "fp": np.zeros(2), "fn": np.zeros(2)}}
    assert coco.spice_micro(details) == {"Color": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}


@pytest.mark.slow
def test_official_metrics_with_java(tmp_path):
    """Real PTB tokenizer, METEOR and SPICE (Java 8) on three images."""
    scores = coco.score_captions(PREDICTIONS, REFERENCES, cache_directory=tmp_path)
    assert list(scores.corpus) == list(coco.METRICS)
    for name, values in scores.per_image.items():
        assert len(values) == 3 and np.isfinite(values).all(), name
        assert math.isfinite(scores.corpus[name])
    assert set(coco.SPICE_CATEGORIES) <= set(scores.spice_details)
    assert scores.corpus["SPICE"] == pytest.approx(scores.per_image["SPICE"].mean())
    assert scores.corpus["CIDEr"] == pytest.approx(scores.per_image["CIDEr"].mean())
    saved = json.loads((tmp_path / scores.reference_cache["key"] / "cache.json").read_text())
    assert saved["images"] == 3
    again = coco.score_captions(
        PREDICTIONS, REFERENCES, metrics=("CIDEr",), cache_directory=tmp_path
    )
    assert again.reference_cache["reused"]
    assert again.per_image["CIDEr"].tolist() == scores.per_image["CIDEr"].tolist()


def test_save_and_load_round_trip(no_java, tmp_path):
    scores = coco.score_captions(PREDICTIONS, REFERENCES, metrics=("Bleu_4", "CIDEr"))
    scores.spice_details = {"Size": {"f": np.asarray([np.nan, 0.5, 1.0])}}
    scores.save(tmp_path / "scores")
    loaded = coco.CaptionScores.load(tmp_path / "scores")
    assert loaded.image_ids == scores.image_ids
    assert loaded.corpus == scores.corpus
    for name, values in scores.per_image.items():
        assert loaded.per_image[name].tolist() == values.tolist()
    assert np.isnan(loaded.spice_details["Size"]["f"][0])
    assert loaded.spice_details["Size"]["f"][1:].tolist() == [0.5, 1.0]
    with pytest.raises(FileExistsError):
        scores.save(tmp_path / "scores")
