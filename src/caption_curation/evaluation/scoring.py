"""Score one reading of a fit from its stored predictions: the official metrics (CIDEr, BLEU,
METEOR, ROUGE-L, SPICE) and the extended metrics, each part saved so that a resumed run computes
only what is missing. Nothing here decodes: the captions are the predictions the fit stored at the
window the selection rule chose."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..config import ModelsConfig
from ..data.tables import CaptionTable
from ..metrics.coco import CaptionScores, score_captions
from ..utils.integrity import require
from ..utils.io import read_json, save_npz, write_json, write_jsonl
from .splits import EvalSplit

if TYPE_CHECKING:
    from ..encoders.clip import ClipTextEncoder
    from ..metrics.concepts import TrainingVocabulary
    from ..metrics.result import MetricResult

EXTENDED_FILES = ("extended_per_image.npz", "extended_lists.jsonl", "extended.json")
Scores = dict[str, dict[str, list[CaptionScores]]]  # method -> domain -> fits in seed order


class EvalResources:
    """What every reading shares, each created on first use (a run whose scores are all saved
    loads none): the training vocabulary, the share of the training captions that mention each COCO
    object (stage 01's ``category_share_file``) and the CLIP text encoder (the only model stage 06
    can load; it decodes no captions)."""

    def __init__(
        self,
        *,
        tables_directory: Path,
        category_share_file: Path,
        models: ModelsConfig,
        root: Path,
        device: str,
    ) -> None:
        self.tables_directory = tables_directory
        self.category_share_file = category_share_file
        self.models = models
        self.root = root
        self.device = device

    @cached_property
    def training_vocabulary(self) -> TrainingVocabulary:
        from ..metrics.concepts import TrainingVocabulary

        return TrainingVocabulary.from_texts(CaptionTable.load(self.tables_directory).texts)

    @cached_property
    def category_share(self) -> dict[str, float]:
        """COCO category -> the share of the training captions that mention it."""
        require(
            self.category_share_file.is_file(),
            f"Stage 01 wrote no {self.category_share_file.name}: {self.category_share_file}",
            repair="Run stage 01 (prepare) again: it records the share of the training captions "
            "that mention each COCO object",
        )
        record = read_json(self.category_share_file)
        return {name: row["share"] for name, row in record["categories"].items()}

    @cached_property
    def encode_text(self) -> ClipTextEncoder:
        from ..encoders.clip import ClipTextEncoder

        return ClipTextEncoder(self.models, self.root, self.device)

    def release(self) -> None:
        """Drop the CLIP text encoder and free the GPU memory it held."""
        self.__dict__.pop("encode_text", None)
        torch.cuda.empty_cache()


def extended_metrics(
    predictions: Sequence[dict],
    split: EvalSplit,
    resources: EvalResources,
    per_image_cider: np.ndarray,
) -> dict[str, MetricResult]:
    """CLIPScore/RefCLIPScore, CHAIR, gender words, CIDEr by image rarity, rare-word recall and
    caption diversity of one fit's predictions (reference side shared through ``split``)."""
    from ..metrics import output_quality as quality
    from ..metrics import rarity

    texts = [row["caption"] for row in predictions]
    vocabulary = resources.training_vocabulary
    side = split.reference_side(
        [row["image_id"] for row in predictions], vocabulary, resources.encode_text
    )
    return {
        "clip": quality.clip_scores_with_encoder(
            texts, split.image_features, resources.encode_text, encoded_references=side.clip
        ),
        "chair": quality.chair(
            texts,
            side.groups,
            training_share=resources.category_share,
            reference_counts=side.object_counts,
        ),
        "gender": quality.gender_statistics(texts, side.groups, reference_flags=side.gender_flags),
        "rarity_cider": rarity.score_by_rarity(
            per_image_cider, side.groups, vocabulary, rarity=side.image_rarity
        ),
        "rare_word_recall": rarity.rare_word_recall(
            texts, side.groups, vocabulary, targets=side.rare_targets
        ),
        "diversity": quality.caption_diversity(texts, vocabulary=vocabulary),
    }


def write_extended(target: Path, predictions: Sequence[dict], extended: dict) -> None:
    """``extended_per_image.npz``, ``extended_lists.jsonl`` and, last (it marks a complete
    save), ``extended.json`` with the summaries."""
    save_npz(
        target / "extended_per_image.npz",
        **{
            f"{name}__{metric}": np.asarray(values)
            for name, value in extended.items()
            for metric, values in value.per_image.items()
        },
    )
    write_jsonl(
        target / "extended_lists.jsonl",
        (
            {
                "image_id": row["image_id"],
                **{
                    f"{name}__{key}": values[index]
                    for name, value in extended.items()
                    for key, values in value.lists.items()
                },
            }
            for index, row in enumerate(predictions)
        ),
    )
    write_json(target / "extended.json", {name: value.summary for name, value in extended.items()})


def extended_complete(target: Path) -> bool:
    return all((target / name).is_file() for name in EXTENDED_FILES)


def score_predictions(
    predictions: Sequence[dict], split: EvalSplit, metrics: Sequence[str]
) -> CaptionScores:
    """The official ``metrics`` of one caption per image of ``split`` (one prediction row per image,
    its ID and caption), against the split's references and prepared reference corpus."""
    return score_captions(
        {row["image_id"]: row["caption"] for row in predictions},
        split.references,
        metrics=metrics,
        corpus=split.corpus,
    )
