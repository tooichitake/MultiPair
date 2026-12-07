"""The output-quality metrics on small hand-countable caption sets."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from caption_curation.metrics.concepts import TrainingVocabulary
from caption_curation.metrics.output_quality import (
    caption_diversity,
    chair,
    clip_score,
    clip_scores_with_encoder,
    gender_statistics,
    jensen_shannon,
    ref_clip_score,
)
from caption_curation.metrics.rarity import (
    caption_rarity,
    image_rarity,
    mean_by_bin,
    rare_word_recall,
    rarity_bins,
    score_by_rarity,
)
from caption_curation.utils.arrays import normalize_rows
from caption_curation.utils.io import write_json


def unit(*values):
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_clip_score_clips_negative_cosines():
    images = np.stack([unit(1, 0), unit(1, 0)])
    texts = np.stack([unit(1, 1), unit(-1, 0)])
    result = clip_score(images, texts)
    assert result.per_image["clipscore"] == pytest.approx([2.5 / np.sqrt(2), 0.0])
    assert result.summary["clipscore"] == pytest.approx(2.5 / np.sqrt(2) / 2)


def test_ref_clip_score_is_harmonic_mean():
    images = np.stack([unit(1, 0), unit(0, 1)])
    texts = np.stack([unit(1, 1), unit(0, 1)])
    references = np.stack([unit(1, 0), unit(1, 1), unit(-1, 0)])
    result = ref_clip_score(images, texts, references, np.asarray([0, 2, 3]))
    clip = 2.5 * np.asarray([1 / np.sqrt(2), 1.0])
    reference = np.asarray([1.0, 0.0])
    expected = 2 * clip * reference / np.maximum(clip + reference, 1e-12)
    assert result.per_image["reference_max_cosine"] == pytest.approx(reference)
    assert result.per_image["refclipscore"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        ref_clip_score(images, texts, references, np.asarray([0, 3]))


def fake_encoder(texts):
    rows = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        rows.append(np.frombuffer(digest, dtype=np.uint8)[:8].astype(np.float32) - 127.5)
    return np.stack(rows)


def test_clip_scores_with_encoder_matches_precomputed_features():
    captions = ["a dog", "a cat", "a kite"]
    references = [["a dog", "dog"], ["a cat"], ["kites", "a kite", "sky"]]
    images = np.random.default_rng(0).normal(size=(3, 8))
    result = clip_scores_with_encoder(
        captions, images, fake_encoder, references=references, batch_size=2
    )
    texts = normalize_rows(fake_encoder(captions))
    flat = normalize_rows(fake_encoder([t for group in references for t in group]))
    expected = ref_clip_score(normalize_rows(images), texts, flat, np.asarray([0, 2, 3, 6]))
    assert result.per_image["refclipscore"] == pytest.approx(expected.per_image["refclipscore"])
    assert result.per_image["reference_max_cosine"][0] == pytest.approx(1.0)


def test_chair_counts_hallucinations_against_reference_objects():
    predictions = ["a dog on a couch", "a cat on a bed", "a view of the sky"]
    references = [["a dog on a sofa", "a puppy"], ["a dog on a bed"], ["blue sky"]]
    result = chair(predictions, references, training_share={}, min_reference_images=1)
    assert result.lists["mentioned"] == [["couch", "dog"], ["bed", "cat"], []]
    assert result.lists["hallucinated"] == [[], ["cat"], []]
    assert result.lists["reference_counts"] == [{"couch": 1, "dog": 2}, {"bed": 1, "dog": 1}, {}]
    assert result.summary["chair_i"] == pytest.approx(1 / 4)
    assert result.summary["chair_s"] == pytest.approx(1 / 3)
    assert result.summary["object_mentions_per_caption"] == pytest.approx(4 / 3)
    assert result.summary["object_recall_micro"] == pytest.approx(3 / 4)
    # dog: 1 of 2 images recalled, couch 1/1, bed 1/1.
    assert result.summary["object_recall_macro"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert result.summary["categories_mentioned"] == 4
    assert result.per_image["has_hallucination"].tolist() == [False, True, False]
    assert np.isnan(result.per_image["object_recall"][2])


def test_jensen_shannon_properties():
    p = np.asarray([1.0, 2.0, 3.0])
    assert jensen_shannon(p, 2 * p) == pytest.approx(0.0)
    assert jensen_shannon(np.asarray([1.0, 0.0]), np.asarray([0.0, 1.0])) == pytest.approx(
        np.log(2)
    )


def test_gender_statistics():
    references = [["a man"] * 3 + ["a person"], ["a woman"] * 3, ["a man", "a woman", "a man"]]
    predictions = ["a woman riding", "a man", "a man"]
    result = gender_statistics(predictions, references)
    assert result.per_image["male_image"].tolist() == [True, False, False]
    assert result.per_image["female_image"].tolist() == [False, True, False]
    assert result.summary["gender_error_on_male_images"] == 1.0
    assert result.summary["gender_error_on_female_images"] == 1.0
    assert result.summary["female_images_called_neutral_or_male"] == 1.0
    assert result.summary["male_to_female_ratio_predictions"] == 2.0
    assert result.summary["male_to_female_ratio_references"] == pytest.approx(5 / 4)
    assert result.per_image["gender_error"].tolist() == [True, True, False]


@pytest.fixture
def vocabulary():
    texts = ["a dog runs", "a dog sleeps", "a dog and a cat", "a zebra grazes"]
    return TrainingVocabulary.from_texts(texts)


def test_caption_and_image_rarity(vocabulary):
    rarity = caption_rarity(["a dog", "a zebra", "the"], vocabulary)
    assert rarity[0] == pytest.approx(-np.log(3 / 4))
    assert rarity[1] == pytest.approx(-np.log(1 / 4))
    assert rarity[2] == 0.0
    # Shared words ("dog") are used when references agree; otherwise every word occurrence.
    values = image_rarity([["a dog runs", "dog"], ["zebra", "cat"]], vocabulary)
    assert values[0] == pytest.approx(-np.log(3 / 4))
    assert values[1] == pytest.approx(np.mean([-np.log(1 / 4), -np.log(1 / 4)]))


def test_rarity_bins_and_means():
    values = np.arange(10, dtype=float)
    bins, edges = rarity_bins(values, bins=5)
    assert edges == pytest.approx(np.quantile(values, [0.2, 0.4, 0.6, 0.8]))
    assert np.bincount(bins).tolist() == [2, 2, 2, 2, 2]
    assert mean_by_bin(values, bins, 6)[:5] == pytest.approx([0.5, 2.5, 4.5, 6.5, 8.5])
    assert mean_by_bin(values, bins, 6)[5] is None  # an empty bin has no mean


def test_a_benchmark_with_an_empty_rarity_bin_has_a_summary_that_json_holds(vocabulary, tmp_path):
    """Six images with the same rarity fall into one bin: the four others are empty, and the
    summary that ``extended.json`` writes says so with ``null``, not with a NaN JSON refuses."""
    references = [["a dog", "dog"]] * 6
    result = score_by_rarity(np.arange(6, dtype=float), references, vocabulary)
    assert result.per_image["rarity_bin"].tolist() == [0] * 6
    assert result.summary["mean_by_bin"] == [2.5, None, None, None, None]
    assert result.summary["images_by_bin"] == [6, 0, 0, 0, 0]
    write_json(tmp_path / "extended.json", {"rarity_cider": result.summary})


def test_score_by_rarity(vocabulary):
    references = [["a dog", "dog"], ["a zebra", "zebra"], ["a cat", "cat"], ["dog", "a dog"]]
    result = score_by_rarity(np.asarray([1.0, 3.0, 2.0, 5.0]), references, vocabulary, bins=2)
    assert result.per_image["rarity_bin"].tolist() == [0, 1, 1, 0]
    assert result.summary["mean_by_bin"] == pytest.approx([3.0, 2.5])


def test_rare_word_recall(vocabulary):
    references = [["a zebra and a cat", "zebra with cat"], ["a dog", "dog"]]
    result = rare_word_recall(["a zebra", "a dog"], references, vocabulary, max_frequency=1)
    assert result.per_image["rare_word_recall"][0] == pytest.approx(0.5)
    assert np.isnan(result.per_image["rare_word_recall"][1])
    assert result.summary["rare_word_recall"] == pytest.approx(0.5)


def test_caption_diversity(vocabulary):
    predictions = ["a dog runs", "a dog runs", "a zebra in snow"]
    result = caption_diversity(predictions, vocabulary=vocabulary, rare_max_frequency=1)
    summary = result.summary
    assert summary["unique_caption_share"] == pytest.approx(2 / 3)
    assert summary["vocabulary_used"] == 6
    assert summary["distinct_1"] == pytest.approx(6 / 10)
    assert summary["distinct_2"] == pytest.approx(5 / 7)
    assert summary["mean_length"] == pytest.approx(10 / 3)
    assert summary["copied_training_caption_share"] == pytest.approx(2 / 3)
    assert summary["novel_caption_share"] == pytest.approx(1 / 3)
    # Rare content tokens: zebra (1), snow (0), runs (1, twice) -> 4 of 10.
    assert summary["rare_word_tokens_share"] == pytest.approx(4 / 10)
    assert result.per_image["same_caption_images"].tolist() == [2, 2, 1]
    assert result.per_image["copied_training_caption"].tolist() == [True, True, False]


def test_chair_reads_the_recall_of_objects_two_references_mention_by_training_band():
    predictions = ["a dog on a couch", "a dog"]
    references = [["a dog on a sofa", "a dog", "a couch"], ["a dog", "a puppy"]]
    share = {"dog": 0.05, "couch": 0.004}  # a rare couch, a dog in 3 to 10 % of the captions
    result = chair(predictions, references, training_share=share, min_reference_images=1)
    bands = {band["band"]: band for band in result.summary["recall_by_band"]}
    assert (bands[0]["instances"], bands[0]["hits"]) == (1, 1)  # the couch, two references
    assert (bands[2]["instances"], bands[2]["hits"]) == (2, 2)  # the dog of both images
    assert bands[3]["recall"] is None
