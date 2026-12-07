"""Object mentions by the frequency of the category in the training captions."""

from __future__ import annotations

import pytest

from caption_curation.metrics import objects
from caption_curation.metrics.objects import (
    RARITY_BAND_EDGES,
    category_band,
    category_counts,
    recall_by_band,
    reference_object_counts,
)
from caption_curation.metrics.word_lists import COCO_CATEGORIES


def test_a_category_belongs_to_the_band_above_an_edge_it_sits_on() -> None:
    assert RARITY_BAND_EDGES == (0.01, 0.03, 0.10)
    assert [
        category_band(share) for share in (0.0, 0.0099, 0.01, 0.029, 0.03, 0.0999, 0.10, 0.6)
    ] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]


def test_the_training_counts_cover_every_coco_category_and_count_a_caption_once() -> None:
    captions, counts = category_counts(
        ["a dog and a dog", "two cats", "a dog on a couch", "the sky"]
    )
    assert captions == 4 and list(counts) == list(COCO_CATEGORIES)
    assert counts["dog"] == 2 and counts["cat"] == 1 and counts["couch"] == 1
    assert sum(counts.values()) == 4 and counts["person"] == 0


def test_the_reference_counts_are_the_references_that_mention_each_object() -> None:
    references = [["a dog on a sofa", "a dog", "a cat"], ["blue sky"]]
    assert reference_object_counts(references) == [{"cat": 1, "couch": 1, "dog": 2}, {}]


def test_the_recall_by_band_reads_the_objects_two_references_mention() -> None:
    share = {"person": 0.45, "dog": 0.05, "couch": 0.02, "kite": 0.004}  # a cat is not in it: 0
    mentioned = [{"person", "dog"}, {"person", "kite"}, {"couch", "cat"}]
    counts = [
        {"person": 5, "dog": 2, "couch": 1, "kite": 3},  # the couch has one reference only
        {"person": 2, "kite": 2, "dog": 1},
        {"couch": 4, "cat": 2},
    ]
    bands = recall_by_band(mentioned, counts, share)
    assert [band["band"] for band in bands] == [0, 1, 2, 3]
    assert [(band["lower"], band["upper"]) for band in bands] == [
        (0.0, 0.01),
        (0.01, 0.03),
        (0.03, 0.10),
        (0.10, None),
    ]
    by_band = {band["band"]: band for band in bands}
    # rare: kite x2 (images 0 and 1) and cat (image 2, no share: 0); hits: kite in image 1, cat
    assert (by_band[0]["instances"], by_band[0]["hits"]) == (3, 2)
    assert by_band[0]["recall"] == pytest.approx(2 / 3)
    assert (by_band[1]["instances"], by_band[1]["hits"]) == (1, 1)  # couch of image 2
    assert (by_band[2]["instances"], by_band[2]["hits"]) == (1, 1)  # dog of image 0
    assert (by_band[3]["instances"], by_band[3]["hits"]) == (2, 2)  # person of images 0 and 1
    assert {"kite", "cat"} <= set(by_band[0]["categories"])
    assert by_band[3]["categories"] == ["person"] or "person" in by_band[3]["categories"]
    assert sum(len(band["categories"]) for band in bands) == len(COCO_CATEGORIES)


def test_a_band_without_an_instance_has_no_recall() -> None:
    bands = recall_by_band([set()], [{"dog": 1}], {"dog": 0.5})  # one reference only
    assert all(band["instances"] == 0 and band["recall"] is None for band in bands)
    assert objects.CONSENSUS_REFERENCES == 2
