"""The benchmark splits stages 05 and 06 read: one reader, so that what a fit scores in every
window and what stage 06 scores again from the stored predictions are the same references, in the
same image order, with the same document frequencies."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.benchmarks import benchmark_spec
from caption_curation.evaluation.scoring import score_predictions
from caption_curation.stages import benchmark_splits, layout
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import write_json
from fakes.benchmark_files import IMAGES, SUBSETS, prepared_context, references_of


def caption_rows(image_ids) -> list[dict]:
    return [{"image_id": image, "caption": f"a dog near the {image}"} for image in image_ids]


def test_a_window_and_stage_06_score_one_split(tmp_path):
    ctx = prepared_context(tmp_path, "coco", "flickr30k", "nocaps")
    benchmarks = benchmark_splits.window_benchmarks(ctx)
    splits = benchmark_splits.EvalSplits(ctx)  # what stage 06 reads: a second, separate loading
    assert [benchmark.name for benchmark in benchmarks] == ["coco", "flickr30k", "nocaps"]
    for benchmark in benchmarks:
        split = splits[benchmark.name]
        assert benchmark.split.image_ids == split.image_ids == IMAGES[benchmark.name]
        assert list(benchmark.split.references) == list(split.references)  # one order, not sorted
        assert benchmark.split.references == {i: references_of(i) for i in IMAGES[benchmark.name]}
        assert benchmark.split.corpus.document_frequency == split.corpus.document_frequency
        np.testing.assert_array_equal(benchmark.split.clip_global[:], split.image_features)
        rows = caption_rows(split.image_ids)
        captions = {row["image_id"]: row["caption"] for row in rows}
        window = benchmark.scorer(captions, benchmark.split.references)
        stored = score_predictions(rows, split, ("CIDEr",))
        assert window.corpus["CIDEr"] == stored.corpus["CIDEr"]
        np.testing.assert_array_equal(window.per_image["CIDEr"], stored.per_image["CIDEr"])
        assert set(benchmark.subsets) == set(benchmark_spec(benchmark.name).subsets)


def test_a_subset_is_a_corpus_of_its_own_images_in_the_order_of_the_split(tmp_path):
    ctx = prepared_context(tmp_path, "coco", "flickr30k", "nocaps")
    nocaps = benchmark_splits.window_benchmarks(ctx)[-1]
    splits = benchmark_splits.EvalSplits(ctx)
    for name, scorer in nocaps.subsets.items():
        part = splits[f"nocaps-{name}"]
        members = [image for image in IMAGES["nocaps"] if SUBSETS[image] == name]
        assert list(scorer.image_ids) == part.image_ids == members
        assert part.store is None and list(part.references) == members
        rows = caption_rows(members)
        captions = {row["image_id"]: row["caption"] for row in rows}
        window = scorer.scorer(captions, {image: references_of(image) for image in members})
        stored = score_predictions(rows, part, ("CIDEr",))
        assert window.corpus["CIDEr"] == stored.corpus["CIDEr"]
        np.testing.assert_array_equal(window.per_image["CIDEr"], stored.per_image["CIDEr"])
    whole = splits["nocaps"].corpus.document_frequency
    assert splits["nocaps-in"].corpus.document_frequency != whole  # the subset's own frequencies


def test_references_that_do_not_match_the_images_stop_both_stages(tmp_path):
    ctx = prepared_context(tmp_path, "coco", "flickr30k", "nocaps")
    directory = layout.benchmark_dir(ctx, "coco", "test")
    write_json(directory / "references.json", {"c0": ["a dog"]})
    with pytest.raises(IntegrityError, match=r"references do not match its images"):
        benchmark_splits.window_benchmarks(ctx)
    with pytest.raises(IntegrityError, match=r"references do not match its images"):
        benchmark_splits.EvalSplits(ctx)["coco"]


def test_a_missing_split_stops_the_stage_with_a_repair_hint(tmp_path):
    ctx = prepared_context(tmp_path, "coco")  # the Flickr30k test split is not prepared
    with pytest.raises(IntegrityError, match=r"(?s)'flickr30k'.*not prepared.*Rerun stage 01"):
        benchmark_splits.require_benchmarks(ctx)
    split = ctx.stage_directory("prepare") / "benchmarks/flickr30k/test"
    write_json(split / "references.json", {})  # prepared, but stage 02 has not encoded it
    with pytest.raises(IntegrityError, match=r"(?s)CLIP features.*Rerun stage 02"):
        benchmark_splits.require_benchmarks(ctx)


def test_the_subsets_of_nocaps_are_prepared_with_it(tmp_path):
    ctx = prepared_context(tmp_path, "coco", "flickr30k", "nocaps")
    benchmark_splits.require_benchmarks(ctx)
    (layout.benchmark_dir(ctx, "nocaps", "validation") / "subsets.json").unlink()
    with pytest.raises(IntegrityError, match=r"has no subsets.json"):
        benchmark_splits.require_benchmarks(ctx)
