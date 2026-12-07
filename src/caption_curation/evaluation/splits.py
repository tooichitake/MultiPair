"""An evaluated split: image IDs, references, the tokenized reference corpus and CLIP features,
with the reference side of the extended metrics built once per split. Stage 05 decodes it in every
window and stage 06 re-scores the stored predictions against it (``stages.benchmark_splits``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from ..data.feature_store import FeatureStore, RowArray
from ..metrics.coco import ReferenceCorpus

if TYPE_CHECKING:
    from ..metrics.concepts import TrainingVocabulary
    from ..metrics.output_quality import ReferenceSide


@dataclass
class EvalSplit:
    """One evaluated domain: image IDs, references, the tokenized reference corpus, CLIP features.

    A subset of a benchmark (NoCaps in, near, out) is a split of its own images and references,
    with a reference corpus of those images alone and no features. The CLIP image features
    (``clip_global``, ``clip_patches``) and the reference side of the extended metrics are opened or
    built on first use and shared by every fit scored on the split.
    """

    domain: str
    image_ids: list[str]
    references: dict[str, list[str]]
    corpus: ReferenceCorpus
    store: FeatureStore | None  # the stage-02 features of the split; None for a subset
    _side: tuple[tuple[str, ...], ReferenceSide] | None = field(default=None, repr=False)

    @cached_property
    def image_features(self) -> np.ndarray:
        """CLIP global features of the split, in image-ID order, in memory."""
        return self.clip_global[:]

    @cached_property
    def clip_global(self) -> RowArray:
        """The CLIP global vectors of the split in image-ID order, opened once (every window of
        every fit decodes from the same array)."""
        return self.store["clip_global"]

    @cached_property
    def clip_patches(self) -> RowArray:
        """The CLIP patch features of the split in image-ID order, opened once."""
        return self.store["clip_patches"]

    def reference_side(
        self,
        image_ids: Sequence[str],
        vocabulary: TrainingVocabulary,
        encode: Callable[[list[str]], np.ndarray] | None,
    ) -> ReferenceSide:
        """The references of ``image_ids`` (in that order) prepared for the extended metrics.

        Built once and reused while the order stays the same (every fit decodes the split in
        image-ID order), so the reference captions are encoded once per split, in the same flat
        order and batches as a per-fit encoding.
        """
        from ..metrics.output_quality import ReferenceSide

        key = tuple(image_ids)
        if self._side is None or self._side[0] != key:
            groups = [self.references[identity] for identity in key]
            self._side = key, ReferenceSide.build(groups, vocabulary, encode)
        return self._side[1]
