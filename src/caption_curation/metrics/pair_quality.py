"""Training-data quality of a pairing (caption row -> image row), from arrays only.

* image reuse: effective images exp(H) of the image-use distribution, unique images, max reuse,
  reuse histogram and survival curve, top-k% share, Gini, captions on heavily reused images;
* feature-space diversity and realism (sample-based, chunked, bounded memory): Vendi score,
  mean pairwise cosine distance, Frechet distance and precision / recall / density / coverage
  (Naeem et al. 2020) against real-image features;
* lexical coverage: concepts and words of the retained captions through a caption x term CSR
  matrix built once (``metrics.concepts.TermMatrix``), retention by caption-rarity bin;
* ``pairing_quality``: all of the above for one method's pairs against shared references built
  once per caption population (``PairingReferences``).

These are proxies: an image used once is not proof of a distinct picture, a retained concept word
is not proof that the concept is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.feature_store import RowArray
from ..utils.io import save_npz, write_json
from .concepts import FREQUENCY_STRATA, TermMatrix, frequency_bins
from .feature_distribution import (
    FeatureMoments,
    Features,
    feature_moments,
    frechet_distance,
    mean_pairwise_cosine_distance,
    precision_recall_density_coverage,
    prepared_block,
    sample_rows,
    vendi_from_moments,
)
from .output_quality import jensen_shannon
from .reuse import reuse_statistics

# A word or concept type is rare when at most this many training captions contain it. Output
# rarity uses its own thresholds (``rarity``).
RARE_TYPE_MAX_FREQUENCY = 20

# --------------------------------------------------------------------------------------------------
# Lexical coverage and retention
# --------------------------------------------------------------------------------------------------


def retained_mask(caption_rows: np.ndarray, num_captions: int) -> np.ndarray:
    """Boolean mask of the captions a pairing keeps (a caption used twice counts once)."""
    mask = np.zeros(num_captions, dtype=bool)
    mask[np.asarray(caption_rows, dtype=np.int64)] = True
    return mask


def concept_coverage(matrix: TermMatrix, caption_rows: np.ndarray) -> list[dict[str, Any]]:
    """Retention of concepts by concept kind and source-frequency stratum.

    Per (kind, stratum): ``concepts`` and ``caption_mentions`` in the whole caption population,
    ``retained_concepts`` (concepts still mentioned by a retained caption) and
    ``retained_caption_mentions``, plus both retention rates. Rows are sorted by (kind, stratum
    position): 1, 2-5, 6-20, 21-100, >100.
    """
    source = matrix.document_frequency()
    retained = matrix.document_frequency(retained_mask(caption_rows, matrix.rows))
    kinds, kind_of = matrix.kinds
    present = source > 0
    group = kind_of * len(FREQUENCY_STRATA) + frequency_bins(source)
    size = len(kinds) * len(FREQUENCY_STRATA)
    concepts = np.bincount(group[present], minlength=size)
    mentions = np.bincount(group[present], weights=source[present], minlength=size)
    kept = np.bincount(group[retained > 0], minlength=size)
    kept_mentions = np.bincount(group, weights=retained, minlength=size)
    rows = []
    for kind_index, kind in enumerate(kinds):
        for stratum_index, stratum in enumerate(FREQUENCY_STRATA):
            cell = kind_index * len(FREQUENCY_STRATA) + stratum_index
            if concepts[cell] == 0:
                continue
            rows.append(
                {
                    "concept_kind": kind,
                    "source_frequency": stratum,
                    "concepts": int(concepts[cell]),
                    "caption_mentions": int(mentions[cell]),
                    "retained_concepts": int(kept[cell]),
                    "retained_caption_mentions": int(kept_mentions[cell]),
                    "concept_retention_rate": float(kept[cell] / concepts[cell]),
                    "caption_mention_retention_rate": float(kept_mentions[cell] / mentions[cell]),
                }
            )
    return rows


def term_retention(
    matrix: TermMatrix,
    caption_rows: np.ndarray,
    *,
    rare_max_frequency: int = RARE_TYPE_MAX_FREQUENCY,
) -> dict[str, int | float]:
    """Term types (words or concepts) still present after curation, overall and for rare types,
    and how far the retained captions' term distribution moved from the source captions'
    (``js_to_source``: Jensen-Shannon divergence in nats of the caption-mention counts; 0 when
    every caption is kept: the shift of the training distribution)."""
    source = matrix.document_frequency()
    retained = matrix.document_frequency(retained_mask(caption_rows, matrix.rows))
    present = source > 0
    rare = present & (source <= rare_max_frequency)
    return {
        "types_total": int(present.sum()),
        "types_kept": int((retained > 0).sum()),
        "rare_types_total": int(rare.sum()),
        "rare_types_kept": int((rare & (retained > 0)).sum()),
        "rare_max_frequency": rare_max_frequency,
        "js_to_source": jensen_shannon(retained, source) if retained.sum() else None,
    }


def concept_js_by_kind(matrix: TermMatrix, caption_rows: np.ndarray) -> dict[str, float | None]:
    """``js_to_source`` within each concept kind (object, attribute, count, relation)."""
    source = matrix.document_frequency()
    retained = matrix.document_frequency(retained_mask(caption_rows, matrix.rows))
    kinds, kind_of = matrix.kinds
    result = {}
    for index, kind in enumerate(kinds):
        members = kind_of == index
        kept = retained[members]
        result[kind] = jensen_shannon(kept, source[members]) if kept.sum() else None
    return result


def retention_by_bin(caption_rows: np.ndarray, bins: np.ndarray, count: int) -> np.ndarray:
    """Share of the captions of each bin (e.g. rarity quintile) that a pairing keeps."""
    bins = np.asarray(bins, dtype=np.int64)
    mask = retained_mask(caption_rows, len(bins))
    sizes = np.bincount(bins, minlength=count)
    kept = np.bincount(bins[mask], minlength=count)
    return kept / np.maximum(sizes, 1)


# --------------------------------------------------------------------------------------------------
# One pairing against shared references
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataMetricOptions:
    """Sample sizes and seeds of the data-side metrics (fixed; not a tuning knob)."""

    prdc_sample: int = 5000  # pairs sampled (seeded) for the exact k-NN PRDC
    prdc_k: int = 5
    seed: int = 4213
    rare_max_frequency: int = RARE_TYPE_MAX_FREQUENCY
    rarity_bins: int = 5
    chunk_rows: int = 8192


DATA_METRICS = DataMetricOptions()


@dataclass
class PairingReferences:
    """Inputs shared by every pairing of one caption population, built once.

    ``image_features`` are the CLIP global features of the pool image index; ``real_features`` the
    normalized CLIP global features of the real validation images (a reference distribution
    only); ``caption_bins`` the caption-rarity bin of every caption row; ``concepts`` is None when
    no dependency parser is available.
    """

    image_features: Features
    real_features: np.ndarray
    real_moments: FeatureMoments
    words: TermMatrix
    concepts: TermMatrix | None
    caption_bins: np.ndarray
    caption_bin_edges: np.ndarray


@dataclass
class PairingQuality:
    """Data-side metrics of one pairing: scalars, concept-coverage rows and per-bin arrays."""

    summary: dict[str, Any]
    concept_coverage: list[dict[str, Any]]
    arrays: dict[str, np.ndarray]


def _frechet_or_none(first: FeatureMoments, second: FeatureMoments) -> float | None:
    """Frechet distance, or None when a set has no more rows than feature dimensions."""
    dimensions = len(first.mean)
    if min(first.count, second.count) <= dimensions:
        return None
    value = frechet_distance(first, second)
    return value if np.isfinite(value) else None


def _prdc_or_none(real: np.ndarray, fake: np.ndarray, k: int) -> dict[str, float | None]:
    if min(len(real), len(fake)) <= k:
        return dict.fromkeys(("precision", "recall", "density", "coverage"))
    return precision_recall_density_coverage(real, fake, k=k, normalize=False)


def pairing_quality(
    caption_rows: np.ndarray,
    image_rows: np.ndarray,
    references: PairingReferences,
    *,
    image_count: int,
) -> PairingQuality:
    """Reuse, feature diversity and realism, word/concept retention and rarity retention."""
    options = DATA_METRICS
    features = references.image_features
    reuse = reuse_statistics(image_rows, num_images=image_count)
    pairs_moments = feature_moments(features, image_rows, chunk_rows=options.chunk_rows)
    unique = np.unique(np.asarray(image_rows, dtype=np.int64))
    unique_moments = feature_moments(features, unique, chunk_rows=options.chunk_rows)
    sample = np.sort(
        np.asarray(image_rows)[sample_rows(len(image_rows), options.prdc_sample, seed=options.seed)]
    )
    fake = prepared_block(features[sample], True)
    retention = retention_by_bin(caption_rows, references.caption_bins, options.rarity_bins)
    summary: dict[str, Any] = {
        **reuse.summary(),
        "vendi_pairs": vendi_from_moments(pairs_moments),
        "mean_pairwise_cosine_distance_pairs": mean_pairwise_cosine_distance(pairs_moments),
        "vendi_unique_images": vendi_from_moments(unique_moments),
        "frechet_to_real_validation": _frechet_or_none(pairs_moments, references.real_moments),
        **{
            f"prdc_{name}": value
            for name, value in _prdc_or_none(references.real_features, fake, options.prdc_k).items()
        },
        "prdc_sample": len(sample),
        "real_validation_images": len(references.real_features),
        "words": term_retention(
            references.words, caption_rows, rare_max_frequency=options.rare_max_frequency
        ),
        "retention_by_caption_rarity_bin": retention.tolist(),
    }
    coverage: list[dict[str, Any]] = []
    if references.concepts is not None:
        summary["concepts"] = term_retention(
            references.concepts, caption_rows, rare_max_frequency=options.rare_max_frequency
        )
        summary["concept_js_by_kind"] = concept_js_by_kind(references.concepts, caption_rows)
        coverage = concept_coverage(references.concepts, caption_rows)
    arrays = {
        "reuse_histogram": reuse.histogram,
        "survival_images": reuse.survival_images,
        "survival_pairs": reuse.survival_pairs,
        "retention_by_caption_rarity_bin": retention,
        "caption_rarity_bin_edges": references.caption_bin_edges,
        "prdc_sample_image_rows": sample,
    }
    if isinstance(features, RowArray):
        features.release()
    return PairingQuality(summary, coverage, arrays)


def save_pairing_quality(
    directory: Path,
    name: str,
    quality: PairingQuality,
    **header: object,
) -> None:
    """``<name>.npz`` (the per-item columns) and ``<name>.json`` (``header``, the options, the
    summary and the concept coverage) of one ``pairing_quality`` call."""
    save_npz(directory / f"{name}.npz", **quality.arrays)
    write_json(
        directory / f"{name}.json",
        {
            **header,
            "options": DATA_METRICS.__dict__,
            "summary": quality.summary,
            "concept_coverage": quality.concept_coverage,
        },
    )
