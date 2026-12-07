"""The inputs shared by the data-side metrics of every pairing (stage 02 per method, stage 04 per
arm): the pool and real CLIP globals, the word and concept matrices and the rarity bins, and the
exposure of the captions."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..metrics.concepts import TermMatrix, TrainingVocabulary, concept_matrix
from ..metrics.exposure import exposure_by_pictures
from ..metrics.pair_quality import (
    DATA_METRICS,
    PairingReferences,
    feature_moments,
    pairing_quality,
    save_pairing_quality,
)
from ..metrics.rarity import caption_rarity, rarity_bins
from ..registry import main_selection
from ..selection.priority import long_caption_class
from ..utils.arrays import normalize_rows
from ..utils.io import read_json
from . import layout

logger = logging.getLogger(__name__)


def pairing_references(
    ctx: RunContext, texts: Sequence[str], stage_dir: Path | None = None
) -> PairingReferences:
    """Inputs shared by every method: pool and real CLIP globals, word/concept matrices, bins.

    ``stage_dir`` is the stage-02 directory (default: this stage's own output).
    """
    stage_dir = ctx.output if stage_dir is None else stage_dir
    pool = FeatureStore.open(stage_dir / layout.FEATURES)
    real_store = FeatureStore.open(
        layout.split_features_dir(stage_dir, ctx.config.own_benchmark, "validation")
    )
    real = normalize_rows(real_store["clip_global"][:], dtype=np.float64)
    model = ctx.path(layout.SPACY_MODEL)
    if model.is_dir():
        with ctx.operation("concept_matrix", captions=len(texts)):
            concepts = concept_matrix(texts, model, ctx.path(layout.CONCEPT_CACHE))
    else:
        logger.warning("No dependency parser at %s: concept coverage is not computed", model)
        concepts = None
    vocabulary = TrainingVocabulary.from_texts(texts, keep_captions=False)
    bins, edges = rarity_bins(caption_rarity(texts, vocabulary), bins=DATA_METRICS.rarity_bins)
    return PairingReferences(
        image_features=pool["clip_global"],
        real_features=real,
        real_moments=feature_moments(real, normalize=False),
        words=TermMatrix.from_words(texts),
        concepts=concepts,
        caption_bins=bins,
        caption_bin_edges=edges,
    )


def exposure_rows(texts: Sequence[str], caption_row: np.ndarray) -> tuple[int, list[dict]]:
    """The exposure of the captions of a set of pairs (``caption_row`` of every pair): the word
    count that defines the long class and the rows of ``metrics.exposure.exposure_by_pictures``.
    The class is the main arm's on this source (the largest word count that leaves the main arm's
    share of the captions in it), the same for every arm and baseline so that they compare."""
    min_words, long_caption = long_caption_class(texts, main_selection().share)
    rows = exposure_by_pictures(
        caption_row, num_captions=len(texts), long_caption=long_caption, min_words=min_words
    )
    return min_words, rows


def write_pairing_quality(
    ctx: RunContext,
    output: Path,
    subsets: Mapping[str, tuple[np.ndarray, np.ndarray]],
    references: Callable[[], PairingReferences],
    *,
    image_count: int,
    key_field: str,
    header: Mapping[str, object],
) -> dict[str, dict]:
    """``<key>.json`` and ``<key>.npz`` of ``pairing_quality`` for every subset (key -> caption
    rows [P] int64, image rows [P]) not yet written to ``output``; returns every subset's summary.

    ``references`` builds the shared inputs and is called only when a subset is missing.
    ``key_field`` names the subset kind (``method`` or ``scope``) in the operation record and the
    file header, which also holds ``header``.
    """
    todo = [key for key in subsets if not (output / f"{key}.json").is_file()]
    if todo:
        shared = references()
        for key in todo:
            caption_rows, image_rows = subsets[key]
            labels = {key_field: key}
            with ctx.operation("pairing_quality", **labels):
                quality = pairing_quality(caption_rows, image_rows, shared, image_count=image_count)
            save_pairing_quality(output, key, quality, **header, **labels)
    return {key: read_json(output / f"{key}.json")["summary"] for key in subsets}
