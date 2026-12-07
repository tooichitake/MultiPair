"""Rarity of captions and of the words a captioner uses: rarity bins of captions and images, the
score by bin and the recall of rare reference words."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from .concepts import (
    TrainingVocabulary,
    content_words,
)
from .result import MetricResult

# Rarity thresholds in training captions containing a word (``TrainingVocabulary.frequency``),
# constants of the metric, not tuned per source: a reference word the prediction should recall is
# rare at <= 500 captions; an output token counts towards ``rare_word_tokens_share`` at <= 200.
RARE_REFERENCE_WORD_MAX_FREQUENCY = 500


RARE_OUTPUT_WORD_MAX_FREQUENCY = 200


def caption_rarity(texts: Sequence[str], vocabulary: TrainingVocabulary) -> np.ndarray:
    """Mean surprisal of each caption's content words (repeats count; 0 without content words)."""
    values = np.empty(len(texts), dtype=np.float64)
    for row, text in enumerate(texts):
        tokens = content_words(text)
        values[row] = np.mean([vocabulary.surprisal(w) for w in tokens]) if tokens else 0.0
    return values


def image_rarity(
    references: Sequence[Sequence[str]], vocabulary: TrainingVocabulary, *, min_agreement: int = 2
) -> np.ndarray:
    """Rarity of an evaluation image: mean surprisal of the content words its references share.

    Words in at least ``min_agreement`` references are used; when no word is shared, every
    reference word occurrence is used instead.
    """
    values = np.empty(len(references), dtype=np.float64)
    for row, group in enumerate(references):
        tokens = [word for text in group for word in set(content_words(text))]
        common = [word for word, count in Counter(tokens).items() if count >= min_agreement]
        selected = common or tokens
        values[row] = np.mean([vocabulary.surprisal(w) for w in selected]) if selected else 0.0
    return values


def rarity_bins(values: np.ndarray, *, bins: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """(bin index of every value, inner edges): quantile bins, 0 = commonest, bins-1 = rarest."""
    values = np.asarray(values, dtype=np.float64)
    edges = np.quantile(values, np.arange(1, bins) / bins)
    return np.searchsorted(edges, values), np.asarray(edges)


def mean_by_bin(values: np.ndarray, bins: np.ndarray, count: int) -> list[float | None]:
    """Mean of ``values`` within each of the ``count`` bins; ``None`` (JSON ``null``) for an empty
    bin, which a list that ``extended.json`` holds cannot spell as a number (a real benchmark has
    no empty bin, a benchmark of a handful of images can)."""
    values, bins = np.asarray(values, dtype=np.float64), np.asarray(bins)
    return [float(values[bins == b].mean()) if (bins == b).any() else None for b in range(count)]


def score_by_rarity(
    per_image_scores: np.ndarray,
    references: Sequence[Sequence[str]],
    vocabulary: TrainingVocabulary,
    *,
    bins: int = 5,
    rarity: np.ndarray | None = None,
) -> MetricResult:
    """Per-image scores (e.g. full-corpus CIDEr) averaged within image-rarity quantile bins.

    This is the rare-concept subset score: the bin of the rarest images is the subset whose
    references use the rarest training words. The document frequency stays that of the full split.
    ``rarity`` is the ``image_rarity`` of ``references`` when already computed.
    """
    if rarity is None:
        rarity = image_rarity(references, vocabulary)
    band, edges = rarity_bins(rarity, bins=bins)
    means = mean_by_bin(per_image_scores, band, bins)
    return MetricResult(
        {"image_rarity": rarity, "rarity_bin": band},
        {
            "mean_by_bin": means,
            "edges": edges.tolist(),
            "images_by_bin": np.bincount(band, minlength=bins).tolist(),
        },
    )


def rare_reference_words(
    references: Sequence[Sequence[str]],
    vocabulary: TrainingVocabulary,
    *,
    max_frequency: int = RARE_REFERENCE_WORD_MAX_FREQUENCY,
    min_agreement: int = 2,
) -> list[list[str]]:
    """The target words of ``rare_word_recall`` of every image: content words in at least
    ``min_agreement`` of its references and in at most ``max_frequency`` training captions."""
    targets = []
    for group in references:
        counts = Counter(word for reference in group for word in set(content_words(reference)))
        targets.append(
            [
                word
                for word, count in counts.items()
                if count >= min_agreement and vocabulary.frequency(word) <= max_frequency
            ]
        )
    return targets


def rare_word_recall(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    vocabulary: TrainingVocabulary,
    *,
    max_frequency: int = RARE_REFERENCE_WORD_MAX_FREQUENCY,
    min_agreement: int = 2,
    targets: Sequence[Sequence[str]] | None = None,
) -> MetricResult:
    """Share of an image's rare reference words (``rare_reference_words``) the prediction says.

    Images without a target word are NaN and excluded from the mean. ``targets`` is the
    ``rare_reference_words`` of ``references`` when already computed.
    """
    if targets is None:
        targets = rare_reference_words(
            references, vocabulary, max_frequency=max_frequency, min_agreement=min_agreement
        )
    if len(predictions) != len(targets):
        raise ValueError("One prediction per image and reference set is required")
    recall = np.full(len(predictions), np.nan)
    counts = np.zeros(len(predictions), dtype=np.int64)
    for row, (text, target) in enumerate(zip(predictions, targets, strict=True)):
        counts[row] = len(target)
        if target:
            said = set(content_words(text))
            recall[row] = sum(word in said for word in target) / len(target)
    defined = ~np.isnan(recall)
    summary = {
        "rare_word_recall": float(recall[defined].mean()) if defined.any() else None,
        "images_with_rare_words": int(defined.sum()),
    }
    return MetricResult({"rare_word_recall": recall, "rare_targets": counts}, summary)
