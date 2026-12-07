"""One window of a fit: every benchmark of the profile decoded, scored and written, the subsets of a
benchmark scored as corpora of their own, and the rows a job keeps."""

from __future__ import annotations

import dataclasses
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caption_curation.benchmarks import benchmark_spec
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.metrics import coco
from caption_curation.metrics.coco import CaptionScores, score_captions
from caption_curation.stages.benchmark_splits import window_scorer
from caption_curation.training.windows import (
    SubsetScorer,
    WindowBenchmark,
    score_benchmark,
    score_window,
    window_row,
)
from caption_curation.utils.io import load_npz, read_json, read_jsonl
from fakes.fit import toy_benchmark


class Recorder:
    """Stands for the decode of a fit kit: one fixed caption per image, the calls in order."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def decode(self, model, benchmark):
        image_ids = benchmark.split.image_ids
        self.calls.append(list(image_ids))
        return [
            {
                "image_id": image,
                "caption": f"caption of {image}",
                "token_ids": [1, 0],
                "log_probability": -2.0,
                "eos_reached": position % 2 == 0,
            }
            for position, image in enumerate(image_ids)
        ]


def constant(cider: float, *, fail: bool = False):
    def scorer(predictions, references):
        assert set(predictions) == set(references)
        if fail:
            raise RuntimeError("scorer failed")
        return CaptionScores(
            list(predictions), {"CIDEr": cider}, {"CIDEr": np.arange(len(predictions), dtype=float)}
        )

    return scorer


def benchmark(name: str, images: int, cider: float, **options) -> WindowBenchmark:
    return toy_benchmark(constant(cider), images=images, name=name, **options)


def window(directory, benchmarks, model=None, decode=None):
    """``score_window`` of a kit that decodes with ``decode`` (the recorder by default)."""
    kit = SimpleNamespace(benchmarks=tuple(benchmarks), decode=(decode or Recorder()).decode)
    return score_window(kit, model or torch.nn.Linear(1, 1), window=3, step=30, directory=directory)


def test_a_window_with_one_benchmark_writes_its_predictions_scores_and_summary(tmp_path):
    decode = Recorder()
    summary = window(tmp_path, [benchmark("coco", 3, 1.1)], decode=decode)
    assert decode.calls == [["v0", "v1", "v2"]]
    assert summary == read_json(tmp_path / "summary.json")
    assert (summary["window"], summary["step"]) == (3, 30) and summary["seconds"] >= 0
    record = summary["benchmarks"]["coco"]
    assert (record["split"], record["images"], record["CIDEr"]) == ("test", 3, 1.1)
    assert record["eos_rate"] == pytest.approx(2 / 3) and record["mean_log_probability"] == -2.0
    assert set(record) == {
        "split",
        "images",
        "CIDEr",
        "decode_seconds",
        "score_seconds",
        "mean_log_probability",
        "eos_rate",
    }
    assert [row["caption"] for row in read_jsonl(tmp_path / "coco/predictions.jsonl")] == [
        "caption of v0",
        "caption of v1",
        "caption of v2",
    ]
    scores = load_npz(tmp_path / "coco/scores.npz")
    assert list(scores) == ["image_ids", "per_image_CIDEr"]  # no subsets, no subset column
    assert scores["image_ids"].tolist() == ["v0", "v1", "v2"]
    assert scores["per_image_CIDEr"].tolist() == [0.0, 1.0, 2.0]


def test_every_benchmark_is_decoded_in_the_order_given_and_written_beside_the_others(tmp_path):
    decode = Recorder()
    benchmarks = [
        benchmark("coco", 3, 1.1),
        benchmark("flickr30k", 2, 0.7),
        benchmark("nocaps", 1, 0.2),
    ]
    summary = window(tmp_path, benchmarks, decode=decode)
    assert decode.calls == [["v0", "v1", "v2"], ["flickr30k0", "flickr30k1"], ["nocaps0"]]
    assert list(summary["benchmarks"]) == ["coco", "flickr30k", "nocaps"]
    assert [summary["benchmarks"][name]["CIDEr"] for name in summary["benchmarks"]] == [
        1.1,
        0.7,
        0.2,
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "coco",
        "flickr30k",
        "nocaps",
        "summary.json",
    ]
    ids = [row["image_id"] for row in read_jsonl(tmp_path / "flickr30k/predictions.jsonl")]
    assert ids == ["flickr30k0", "flickr30k1"]
    assert load_npz(tmp_path / "flickr30k/scores.npz")["image_ids"].tolist() == ids


def test_a_benchmark_with_subsets_scores_each_as_a_corpus_of_its_own_images(tmp_path):
    subsets = {"in": [0, 1], "near": [2, 3, 4], "out": [5]}
    nocaps = toy_benchmark(constant(0.3), images=6, name="nocaps", subsets=subsets)
    summary = window(tmp_path, [benchmark("coco", 2, 1.0), nocaps])
    record = summary["benchmarks"]["nocaps"]
    assert (record["split"], record["images"], record["CIDEr"]) == ("validation", 6, 0.3)
    assert record["subsets"] == {
        "in": {"images": 2, "CIDEr": 0.3},
        "near": {"images": 3, "CIDEr": 0.3},
        "out": {"images": 1, "CIDEr": 0.3},
    }
    assert "subsets" not in summary["benchmarks"]["coco"]
    scores = load_npz(tmp_path / "nocaps/scores.npz")
    assert scores["subset"].tolist() == ["in", "in", "near", "near", "near", "out"]
    assert len(scores["per_image_CIDEr"]) == len(scores["image_ids"]) == 6


@pytest.fixture
def whitespace_tokenizer(monkeypatch):
    def tokenize(captions):
        return {
            key: [" ".join(re.findall(r"[a-z0-9]+", text.lower())) for text in texts]
            for key, texts in captions.items()
        }

    monkeypatch.setattr(coco, "ptb_tokenize", tokenize)


def test_a_subset_cider_is_the_cider_of_a_corpus_of_the_subset_alone(
    tmp_path, whitespace_tokenizer
):
    """The document frequencies of CIDEr are those of the subset's own references, not of the
    benchmark's: scoring the subset's predictions on a separate corpus gives the recorded value."""
    texts = [
        ("a dog on grass", "dogs run on grass"),
        ("a cat on a couch", "two cats on a couch"),
        ("a man on a bike", "a cyclist on a road"),
        ("a plane in the sky", "an airplane flying"),
        ("a boat on water", "boats on a lake"),
        ("a red bus", "a bus on the street"),
    ]
    ids = [f"n{index}" for index in range(6)]
    references = {image: list(pair) for image, pair in zip(ids, texts, strict=True)}
    predictions = [
        {"image_id": image, "caption": text[0], "token_ids": [], "log_probability": 0.0}
        | {"eos_reached": True}
        for image, text in zip(ids, texts, strict=True)
    ]
    groups = {"in": ids[:2], "near": ids[2:4], "out": ids[4:]}
    cache = tmp_path / "cache"
    captions = {row["image_id"]: row["caption"] for row in predictions}

    def split_of(domain, members):
        member_references = {m: references[m] for m in members}
        corpus = coco.prepare_references(member_references, cache_directory=cache)
        return EvalSplit(domain, list(members), member_references, corpus, None)

    whole = split_of("nocaps", ids)
    nocaps = WindowBenchmark(
        benchmark_spec("nocaps"),
        whole,
        window_scorer(whole),
        {
            name: SubsetScorer(tuple(members), window_scorer(split_of(f"nocaps-{name}", members)))
            for name, members in groups.items()
        },
    )
    result = score_benchmark(nocaps, predictions)
    for name, members in groups.items():
        members_references = {m: references[m] for m in members}
        alone = score_captions(
            {m: captions[m] for m in members},
            members_references,
            metrics=("CIDEr",),
            corpus=coco.prepare_references(members_references),
        )
        assert result.subsets[name].corpus["CIDEr"] == alone.corpus["CIDEr"]
    parent = result.corpus.per_image["CIDEr"]
    assert not np.allclose(parent[:2], result.subsets["in"].per_image["CIDEr"])  # not the parent's


def test_a_window_killed_during_a_benchmark_has_no_summary(tmp_path):
    benchmarks = [benchmark("coco", 3, 1.1), toy_benchmark(constant(0.7, fail=True), name="nocaps")]
    with pytest.raises(RuntimeError, match="scorer failed"):
        window(tmp_path, benchmarks)
    assert not (tmp_path / "summary.json").exists()  # the window is decoded again as a whole
    assert (tmp_path / "coco/predictions.jsonl").is_file()
    summary = window(tmp_path, [benchmark("coco", 3, 1.1), benchmark("nocaps", 7, 0.7)])
    assert summary["benchmarks"]["nocaps"]["CIDEr"] == 0.7


def test_the_random_state_is_the_same_after_every_decode(tmp_path):
    class Drawing(Recorder):
        def decode(self, model, benchmark):
            torch.rand(3)  # a decode that consumes random numbers
            return super().decode(model, benchmark)

    model = torch.nn.Linear(1, 1)  # built before the seed: its initialisation draws numbers
    torch.manual_seed(5)
    expected = torch.rand(1).item()
    torch.manual_seed(5)
    window(tmp_path, [benchmark("coco", 3, 1.0), benchmark("flickr30k", 2, 0.7)], model, Drawing())
    assert torch.rand(1).item() == expected


def test_the_job_row_has_the_cider_of_every_domain_with_the_subsets_named_by_their_benchmark():
    summary = {
        "window": 2,
        "step": 20,
        "seconds": 3.0,
        "benchmarks": {
            "coco": {"CIDEr": 1.0},
            "nocaps": {
                "CIDEr": 0.6,
                "subsets": {"in": {"CIDEr": 0.7}, "near": {"CIDEr": 0.6}, "out": {"CIDEr": 0.5}},
            },
        },
    }
    assert window_row(summary) == {
        "window": 2,
        "step": 20,
        "CIDEr": {
            "coco": 1.0,
            "nocaps": 0.6,
            "nocaps-in": 0.7,
            "nocaps-near": 0.6,
            "nocaps-out": 0.5,
        },
    }


def test_the_benchmark_record_is_frozen():
    record = benchmark("flickr30k", 1, 0.7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.scorer = None
    assert record.name == "flickr30k"
