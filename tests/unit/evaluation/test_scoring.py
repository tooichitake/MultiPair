"""``evaluation.scoring``: the metrics of stored predictions."""

from __future__ import annotations

import pytest

from caption_curation.config import ModelsConfig
from caption_curation.evaluation import scoring as evaluation_scoring
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import write_json
from fakes.fits import IMAGES, caption, fake_corpus_scores


def test_score_predictions_scores_one_caption_per_image_against_the_splits_references(
    monkeypatch,
):
    seen = {}

    def score_captions(predictions, references, *, metrics, corpus):
        seen.update(predictions=predictions, references=references, metrics=metrics, corpus=corpus)
        return fake_corpus_scores(predictions, metrics)

    monkeypatch.setattr(evaluation_scoring, "score_captions", score_captions)
    references = {image: ["a dog"] for image in IMAGES}
    split = EvalSplit("coco", IMAGES, references, "corpus", None)
    rows = [
        {"image_id": image, "caption": caption("sync", 0.5, number), "log_probability": -1.0}
        for number, image in enumerate(IMAGES)
    ]
    scores = evaluation_scoring.score_predictions(rows, split, ("Bleu_4", "CIDEr"))
    assert list(seen["predictions"]) == IMAGES and seen["references"] is references
    assert seen["metrics"] == ("Bleu_4", "CIDEr") and seen["corpus"] == "corpus"
    assert scores.corpus["CIDEr"] == pytest.approx(0.5)
    assert scores.image_ids == IMAGES


def test_the_category_share_of_the_resources_is_stage_01s_record_of_the_training_captions(
    tmp_path,
):
    record = {
        "captions": 4,
        "categories": {
            "dog": {"captions": 1, "share": 0.25},
            "cat": {"captions": 0, "share": 0.0},
        },
    }
    write_json(tmp_path / "category_share.json", record)
    resources = evaluation_scoring.EvalResources(
        tables_directory=tmp_path,
        category_share_file=tmp_path / "category_share.json",
        models=ModelsConfig(),
        root=tmp_path,
        device="cpu",
    )
    assert resources.category_share == {"dog": 0.25, "cat": 0.0}


def test_stage_06_stops_with_the_command_to_run_when_stage_01_wrote_no_category_share(tmp_path):
    resources = evaluation_scoring.EvalResources(
        tables_directory=tmp_path,
        category_share_file=tmp_path / "category_share.json",
        models=ModelsConfig(),
        root=tmp_path,
        device="cpu",
    )
    with pytest.raises(IntegrityError, match=r"wrote no category_share\.json") as raised:
        _ = resources.category_share
    assert "stage 01" in raised.value.repair
