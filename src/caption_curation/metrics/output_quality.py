"""Quality of captioner outputs beyond the official COCO suite (post-hoc, descriptive).

Every function returns a ``MetricResult``: per-image arrays aligned with the input order plus
corpus summaries.

* CLIPScore / RefCLIPScore (Hessel et al. 2021) from precomputed L2-normalized CLIP features;
* approximate CHAIR (Rohrbach et al. 2018): the 80 COCO categories found through a synonym list,
  with the union of the reference captions' objects as ground truth (no instance annotations);
* caption diversity: distinct-n, vocabulary, unique and novel captions, copy rate of training
  captions;
* gender words: errors on images whose references agree on one gender, mention ratios.

The words and synonym lists live in ``metrics.word_lists``; rarity is in ``metrics.rarity``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.arrays import normalize_rows
from .concepts import (
    TrainingVocabulary,
    gender_mentions,
    is_content_word,
    mentioned_objects,
    words,
)
from .objects import recall_by_band, reference_object_counts
from .rarity import RARE_OUTPUT_WORD_MAX_FREQUENCY, image_rarity, rare_reference_words
from .result import MetricResult
from .word_lists import COCO_CATEGORIES

# Hessel et al.'s w in CLIP-S = w * max(cos, 0). Equal to the PCM-Net loss scale
# (``models.loss.SCORE_SCALE``) by coincidence of convention, not the same quantity: a metric
# definition must not move with the training loss, so the two are defined separately.
CLIP_SCORE_WEIGHT = 2.5


# --------------------------------------------------------------------------------------------------
# CLIPScore
# --------------------------------------------------------------------------------------------------


def clip_score(
    image_features: np.ndarray, text_features: np.ndarray, *, weight: float = CLIP_SCORE_WEIGHT
) -> MetricResult:
    """CLIP-S = w * max(cos(image, caption), 0) for every image (features already normalized)."""
    images, texts = np.asarray(image_features), np.asarray(text_features)
    if images.shape != texts.shape:
        raise ValueError(f"Image {images.shape} and caption {texts.shape} features differ")
    cosine = (images * texts).sum(axis=1)
    scores = weight * np.clip(cosine, 0, None)
    return MetricResult(
        {"cosine": cosine, "clipscore": scores},
        {"clipscore": float(scores.mean()), "cosine": float(cosine.mean()), "weight": weight},
    )


def ref_clip_score(
    image_features: np.ndarray,
    text_features: np.ndarray,
    reference_features: np.ndarray,
    reference_offsets: np.ndarray,
    *,
    weight: float = CLIP_SCORE_WEIGHT,
) -> MetricResult:
    """RefCLIP-S: harmonic mean of CLIP-S and max(max_r cos(caption, reference r), 0).

    ``reference_features`` stacks the normalized features of every reference caption;
    ``reference_offsets`` (length images + 1) delimits the references of each image.
    """
    base = clip_score(image_features, text_features, weight=weight)
    texts = np.asarray(text_features)
    references = np.asarray(reference_features)
    offsets = np.asarray(reference_offsets, dtype=np.int64)
    if len(offsets) != len(texts) + 1 or offsets[-1] != len(references):
        raise ValueError("reference_offsets must have one entry per image plus one")
    reference_max = np.empty(len(texts), dtype=np.float64)
    for row in range(len(texts)):
        begin, end = offsets[row], offsets[row + 1]
        if end <= begin:
            raise ValueError(f"Image {row} has no reference features")
        reference_max[row] = max(float((references[begin:end] @ texts[row]).max()), 0.0)
    clip = base.per_image["clipscore"]
    scores = 2 * clip * reference_max / np.maximum(clip + reference_max, 1e-12)
    per_image = {**base.per_image, "reference_max_cosine": reference_max, "refclipscore": scores}
    summary = {**base.summary, "refclipscore": float(scores.mean())}
    return MetricResult(per_image, summary)


def encode_texts(
    texts: Sequence[str], encode: Callable[[list[str]], np.ndarray], *, batch_size: int = 512
) -> np.ndarray:
    """Encode texts in batches with ``encode`` (any CLIP text tower) and L2-normalize them."""
    blocks = [
        np.asarray(encode(list(texts[start : start + batch_size])), dtype=np.float32)
        for start in range(0, len(texts), batch_size)
    ]
    return normalize_rows(np.concatenate(blocks))


def encode_references(
    references: Sequence[Sequence[str]],
    encode: Callable[[list[str]], np.ndarray],
    *,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """(normalized features of every reference caption, flat in image order; offsets of each
    image's references, length images + 1) for ``ref_clip_score``."""
    flat = [text for group in references for text in group]
    offsets = np.concatenate(([0], np.cumsum([len(group) for group in references])))
    return encode_texts(flat, encode, batch_size=batch_size), offsets


def clip_scores_with_encoder(
    captions: Sequence[str],
    image_features: np.ndarray,
    encode: Callable[[list[str]], np.ndarray],
    *,
    references: Sequence[Sequence[str]] | None = None,
    encoded_references: tuple[np.ndarray, np.ndarray] | None = None,
    batch_size: int = 512,
    weight: float = CLIP_SCORE_WEIGHT,
) -> MetricResult:
    """CLIPScore, and RefCLIPScore when ``references`` (or their ``encode_references`` result,
    computed once per split) are given, with a text-encoder callable."""
    images = normalize_rows(image_features)
    texts = encode_texts(captions, encode, batch_size=batch_size)
    if encoded_references is None and references is not None:
        encoded_references = encode_references(references, encode, batch_size=batch_size)
    if encoded_references is None:
        return clip_score(images, texts, weight=weight)
    reference_features, offsets = encoded_references
    return ref_clip_score(images, texts, reference_features, offsets, weight=weight)


# --------------------------------------------------------------------------------------------------
# CHAIR and object mentions
# --------------------------------------------------------------------------------------------------


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (nats) of two count vectors (normalized here)."""
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    middle = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        positive = a > 0
        return float(np.sum(a[positive] * np.log(a[positive] / b[positive])))

    return 0.5 * kl(p, middle) + 0.5 * kl(q, middle)


def chair(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    *,
    training_share: Mapping[str, float],
    min_reference_images: int = 5,
    reference_counts: Sequence[Mapping[str, int]] | None = None,
) -> MetricResult:
    """Approximate CHAIR and object-mention statistics of predictions against their references.

    An object is hallucinated when the prediction mentions a COCO category that none of the image's
    references mention. CHAIRi = hallucinated mentions / all mentions; CHAIRs = share of captions
    with at least one hallucination. Macro recall averages per-category recall over categories that
    at least ``min_reference_images`` images' references mention. ``recall_by_band`` reads the
    recall of the objects several references mention by how often the training captions mention
    the category (``training_share``: category -> share of training captions;
    ``objects.recall_by_band``). ``reference_counts`` is the ``reference_object_counts`` of
    ``references`` when already computed; the list ``reference_counts`` of the result is the
    number of references that mention each of an image's reference objects.
    """
    if len(predictions) != len(references):
        raise ValueError("One prediction per image and reference set is required")
    mentioned = [mentioned_objects(text) for text in predictions]
    if reference_counts is None:
        reference_counts = reference_object_counts(references)
    truth = [set(counts) for counts in reference_counts]
    hallucinated = [found - true for found, true in zip(mentioned, truth, strict=True)]
    correct = [found & true for found, true in zip(mentioned, truth, strict=True)]
    mentions = np.asarray([len(found) for found in mentioned], dtype=np.int64)
    errors = np.asarray([len(found) for found in hallucinated], dtype=np.int64)
    reference_images = Counter(category for true in truth for category in true)
    predicted_counts = Counter(category for found in mentioned for category in found)
    recall_per_category = [
        sum(
            category in found
            for found, true in zip(mentioned, truth, strict=True)
            if category in true
        )
        / reference_images[category]
        for category in COCO_CATEGORIES
        if reference_images[category] >= min_reference_images
    ]
    predicted = np.asarray([predicted_counts[c] for c in COCO_CATEGORIES], float) + 1e-9
    expected = np.asarray([reference_images[c] for c in COCO_CATEGORIES], float) + 1e-9
    reference_total = sum(len(true) for true in truth)
    summary = {
        "chair_i": int(errors.sum()) / max(int(mentions.sum()), 1),
        "chair_s": float(np.mean(errors > 0)),
        "object_mentions_per_caption": int(mentions.sum()) / len(predictions),
        "object_recall_micro": sum(len(found) for found in correct) / max(reference_total, 1),
        "object_recall_macro": float(np.mean(recall_per_category)) if recall_per_category else None,
        "categories_mentioned": int(sum(1 for c in COCO_CATEGORIES if predicted_counts[c])),
        "object_js_to_references": jensen_shannon(predicted, expected),
        "recall_by_band": recall_by_band(mentioned, reference_counts, training_share),
    }
    per_image = {
        "object_mentions": mentions,
        "hallucinated_objects": errors,
        "has_hallucination": errors > 0,
        "reference_objects": np.asarray([len(true) for true in truth], dtype=np.int64),
        "object_recall": np.asarray(
            [len(c) / len(t) if t else np.nan for c, t in zip(correct, truth, strict=True)]
        ),
    }
    lists = {
        "mentioned": [sorted(found) for found in mentioned],
        "hallucinated": [sorted(found) for found in hallucinated],
        "reference": [sorted(true) for true in truth],
        "reference_counts": [dict(counts) for counts in reference_counts],
    }
    return MetricResult(per_image, summary, lists)


# --------------------------------------------------------------------------------------------------
# Gender words
# --------------------------------------------------------------------------------------------------


def reference_gender_flags(references: Sequence[Sequence[str]]) -> list[list[tuple[bool, bool]]]:
    """``gender_mentions`` of every reference caption, grouped by image."""
    return [[gender_mentions(text) for text in group] for group in references]


def gender_statistics(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    *,
    min_agreement: int = 3,
    reference_flags: Sequence[Sequence[tuple[bool, bool]]] | None = None,
) -> MetricResult:
    """Gender-word errors and mention ratios (frozen rules).

    An image is "male" when at least ``min_agreement`` references use only male words and none uses
    a female word (and symmetrically "female"). Errors: a female word on a male image; a male word
    without a female word on a female image. Ratios compare male to female mentions in predictions
    and references (bias amplification). ``reference_flags`` is the ``reference_gender_flags`` of
    ``references`` when already computed.
    """
    if len(predictions) != len(references):
        raise ValueError("One prediction per image and reference set is required")
    if reference_flags is None:
        reference_flags = reference_gender_flags(references)
    male_image = np.asarray(
        [
            sum(m and not f for m, f in flags) >= min_agreement and not any(f for _, f in flags)
            for flags in reference_flags
        ]
    )
    female_image = np.asarray(
        [
            sum(f and not m for m, f in flags) >= min_agreement and not any(m for m, _ in flags)
            for flags in reference_flags
        ]
    )
    flags = [gender_mentions(text) for text in predictions]
    says_male = np.asarray([m for m, _ in flags])
    says_female = np.asarray([f for _, f in flags])
    reference_male = sum(sum(m for m, _ in group) for group in reference_flags)
    reference_female = sum(sum(f for _, f in group) for group in reference_flags)

    def share(values: np.ndarray, mask: np.ndarray) -> float | None:
        return float(np.mean(values[mask])) if mask.any() else None

    summary = {
        "male_images": int(male_image.sum()),
        "female_images": int(female_image.sum()),
        "gender_error_on_male_images": share(says_female, male_image),
        "gender_error_on_female_images": share(says_male & ~says_female, female_image),
        "female_images_called_neutral_or_male": share(~says_female, female_image),
        "male_images_called_neutral_or_female": share(~says_male, male_image),
        "male_to_female_ratio_predictions": int(says_male.sum()) / max(int(says_female.sum()), 1),
        "male_to_female_ratio_references": reference_male / max(reference_female, 1),
    }
    per_image = {
        "male_image": male_image,
        "female_image": female_image,
        "says_male": says_male,
        "says_female": says_female,
        "gender_error": (male_image & says_female) | (female_image & says_male & ~says_female),
    }
    return MetricResult(per_image, summary)


# --------------------------------------------------------------------------------------------------
# Diversity
# --------------------------------------------------------------------------------------------------


def caption_diversity(
    predictions: Sequence[str],
    *,
    vocabulary: TrainingVocabulary | None = None,
    rare_max_frequency: int = RARE_OUTPUT_WORD_MAX_FREQUENCY,
) -> MetricResult:
    """Corpus diversity of model outputs.

    distinct-n = distinct n-grams / all n-grams over the corpus (words: lower-case alphabetic
    tokens). With a training ``vocabulary``: copy rate (prediction equals a training caption after
    normalization), novel-caption share, and the share of tokens that are rare content words in
    training (``is_content_word``: stop words and one-letter words never count as rare).
    """
    if not predictions:
        raise ValueError("No predictions to measure")
    tokens = [words(text) for text in predictions]
    unigrams = Counter(word for sequence in tokens for word in sequence)
    bigrams = Counter(
        tuple(sequence[i : i + 2]) for sequence in tokens for i in range(len(sequence) - 1)
    )
    total_unigrams, total_bigrams = sum(unigrams.values()), sum(bigrams.values())
    repeats = Counter(predictions)
    per_image: dict[str, np.ndarray] = {
        "length": np.asarray([len(sequence) for sequence in tokens], dtype=np.int64),
        "same_caption_images": np.asarray([repeats[text] for text in predictions], dtype=np.int64),
    }
    summary: dict[str, Any] = {
        "captions": len(predictions),
        "unique_caption_share": len(repeats) / len(predictions),
        "vocabulary_used": len(unigrams),
        "distinct_1": len(unigrams) / max(total_unigrams, 1),
        "distinct_2": len(bigrams) / max(total_bigrams, 1),
        "mean_length": total_unigrams / len(predictions),
    }
    if vocabulary is not None:
        if not vocabulary.normalized_captions:
            raise ValueError("The vocabulary was built without its normalized training captions")
        copied = np.asarray(
            [" ".join(sequence) in vocabulary.normalized_captions for sequence in tokens]
        )
        per_image["copied_training_caption"] = copied
        summary["copied_training_caption_share"] = float(copied.mean())
        summary["novel_caption_share"] = float(1.0 - copied.mean())
        rare = sum(
            count
            for word, count in unigrams.items()
            if vocabulary.frequency(word) <= rare_max_frequency and is_content_word(word)
        )
        summary["rare_word_tokens_share"] = rare / max(total_unigrams, 1)
    return MetricResult(per_image, summary)


# --------------------------------------------------------------------------------------------------
# Reference side of one evaluation split
# --------------------------------------------------------------------------------------------------


@dataclass
class ReferenceSide:
    """Reference-side inputs of the metrics above for one evaluation split, in image order.

    Built once per split and shared by every fit scored on it: each metric given these values
    returns exactly what it computes from the raw references (``clip`` is the
    ``encode_references`` result, None without a text encoder).
    """

    groups: list[list[str]]
    object_counts: list[dict[str, int]]
    gender_flags: list[list[tuple[bool, bool]]]
    image_rarity: np.ndarray
    rare_targets: list[list[str]]
    clip: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def build(
        cls,
        groups: Sequence[Sequence[str]],
        vocabulary: TrainingVocabulary,
        encode: Callable[[list[str]], np.ndarray] | None = None,
        *,
        batch_size: int = 512,
    ) -> ReferenceSide:
        groups = [list(group) for group in groups]
        return cls(
            groups=groups,
            object_counts=reference_object_counts(groups),
            gender_flags=reference_gender_flags(groups),
            image_rarity=image_rarity(groups, vocabulary),
            rare_targets=rare_reference_words(groups, vocabulary),
            clip=None
            if encode is None
            else encode_references(groups, encode, batch_size=batch_size),
        )
