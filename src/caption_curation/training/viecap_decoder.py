"""The decode of a ViECap model: entity retrieval, the hard prompt, the search and the records.

A decode takes the CLIP vectors of the images of a benchmark, retrieves the entities of each image
from the benchmark's own entity vocabulary (``[viecap.retrieval.<benchmark>]``), writes them into
the hard prompt of training (``data.viecap_text``), lets the model search the caption and returns
one prediction record per image, with the keys of the PCM-Net decode. The decoder holds what a
decode reads besides the model: the entity vocabularies (CLIP text banks and the pieces of their
hard prompts) and the text decoder with the stop tokens of the GPT-2 tokenizer. It is built once
by the stage and keeps no state between decodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor

from ..config.viecap import ViecapConfig, ViecapModelConfig
from ..data.feature_store import RowArray
from ..data.viecap_text import PromptPieces, build_prompt_ids, scoring_text
from ..models.viecap import ViecapModel
from ..models.viecap_decoding import beam_search, pack_prefix
from ..retrieval.entity_bank import retrieve_entities


@dataclass(frozen=True)
class EntityVocabulary:
    """One entity vocabulary: ``embeddings`` [V, D] float32 unit-norm CLIP text vectors of its V
    names (the prompt ensemble of ``retrieval.entity_bank``) and the ``pieces`` that write the
    names of the vocabulary into the hard prompt."""

    embeddings: Tensor
    pieces: PromptPieces

    def __post_init__(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError("The embeddings of a vocabulary must have the shape [V, D]")
        norms = self.embeddings.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
            raise ValueError("The embeddings of a vocabulary must have unit norm")


@dataclass(frozen=True)
class ViecapDecoder:
    """What a decode needs besides the model: the vocabularies by name (float32, on the device of
    the model), the tokenizer's decoder (token ids to text) and the ids of the tokens that end a
    caption ("." and " ."). ``build`` makes one for a model of a given configuration."""

    vocabularies: Mapping[str, EntityVocabulary]
    decode_text: Callable[[Sequence[int]], str]
    stop_token_ids: tuple[int, ...]

    @classmethod
    def build(
        cls,
        vocabularies: Mapping[str, EntityVocabulary],
        decode_text: Callable[[Sequence[int]], str],
        stop_token_ids: Sequence[int],
        *,
        model: ViecapModelConfig,
        device: str,
    ) -> ViecapDecoder:
        """The decoder of models of configuration ``model`` on ``device``: the stop tokens must
        be inside the vocabulary of its language model and every bank as wide as its CLIP vectors;
        the banks are copied to the device once, as float32."""
        if not all(0 <= token < model.vocab_size for token in stop_token_ids):
            raise ValueError("The stop tokens must be inside the vocabulary of the language model")
        for name, vocabulary in vocabularies.items():
            width = vocabulary.embeddings.shape[1]
            if width != model.clip_dim:
                raise ValueError(
                    f"The embeddings of the vocabulary {name!r} are {width} wide, the CLIP "
                    f"vectors of the model {model.clip_dim}"
                )
        return cls(
            {
                name: EntityVocabulary(vocabulary.embeddings.float().to(device), vocabulary.pieces)
                for name, vocabulary in vocabularies.items()
            },
            decode_text,
            tuple(stop_token_ids),
        )

    @torch.inference_mode()
    def decode(
        self,
        model: ViecapModel,
        *,
        image_global: RowArray,
        image_ids: Sequence[str],
        benchmark: str,
        recipe: ViecapConfig,
    ) -> list[dict]:
        """One prediction per image of ``image_ids``, in order: ``image_id``, ``caption``,
        ``token_ids``, ``log_probability`` and ``eos_reached``.

        The CLIP vectors are the rows of ``image_global``, one per image ID. The entities are the
        ``recipe.retrieval_top_k`` classes of the benchmark's vocabulary whose probability
        (softmax at ``recipe.retrieval_temperature``) is at or above the threshold of the
        benchmark's entry (an unknown benchmark is an error). The caption is the scoring text of
        the best hypothesis of the search the entry names: the beam search of ``recipe.beam_size``
        hypotheses, or of one for the greedy entry. ``token_ids`` are its tokens up to its length
        (the stop token included), ``log_probability`` their summed log-probability and
        ``eos_reached`` whether it ended on a stop token. Token limit and chunk size come from
        ``recipe``. The model is left in eval mode and nothing else of it changes.
        """
        entry = recipe.retrieval_entry(benchmark)
        if entry.vocabulary not in self.vocabularies:
            raise RuntimeError(f"The retrieval vocabulary {entry.vocabulary!r} is not prepared")
        model.eval()
        vocabulary = self.vocabularies[entry.vocabulary]
        beam_size = 1 if entry.search == "greedy" else recipe.beam_size
        predictions = []
        for start in range(0, len(image_ids), recipe.decode_batch_size):
            chunk = np.arange(start, min(start + recipe.decode_batch_size, len(image_ids)))
            features = torch.from_numpy(np.asarray(image_global.take(chunk), dtype=np.float32))
            features = F.normalize(features.to(model.device), dim=-1)  # [B, 512]
            entities = retrieve_entities(
                features,
                vocabulary.embeddings,
                top_k=recipe.retrieval_top_k,
                temperature=recipe.retrieval_temperature,
                threshold=entry.threshold,
            )
            prefix, valid = pack_prefix(
                model.soft_prompt(features),
                [build_prompt_ids(vocabulary.pieces, retrieved) for retrieved in entities],
                model.language_model.transformer.wte,
            )
            best = beam_search(
                model.language_model,
                prefix,
                valid,
                beam_size=beam_size,
                max_new_tokens=recipe.max_length,
                stop_token_ids=self.stop_token_ids,
            )
            keys = image_ids[start : start + len(chunk)]
            for key, ids, length, stopped, score in zip(
                keys,
                best.token_ids.tolist(),
                best.lengths.tolist(),
                best.stopped.tolist(),
                best.scores.tolist(),
                strict=True,
            ):
                ids = ids[:length]
                predictions.append(
                    {
                        "image_id": key,
                        "caption": scoring_text(self.decode_text(ids)),
                        "token_ids": ids,
                        "log_probability": float(score),
                        "eos_reached": stopped,
                    }
                )
        return predictions
