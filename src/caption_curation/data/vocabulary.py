"""The PCM-Net caption vocabulary and the concept embeddings its visual encoder reads."""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from ..models.decoding import BOS_EOS
from ..utils.integrity import require


def read_vocabulary(path: Path | str) -> list[str]:
    """PCM-Net decoder vocabulary: index 0 is BOS/EOS ``.``, file lines start at index 1."""
    words = [".", *Path(path).read_text(encoding="utf-8").splitlines()]
    require(
        len(words) >= 3 and len(set(words[1:])) == len(words[1:]),
        f"The decoder vocabulary {path} must have unique lines",
        repair="Check the PCM-Net vocabulary asset",
    )
    return words


@dataclass(frozen=True)
class CaptionVocabulary:
    """PCM-Net vocabulary: index 0 is both BOS and EOS; file words start at index 1."""

    words: tuple[str, ...]

    @classmethod
    def from_file(cls, path: Path | str) -> CaptionVocabulary:
        return cls(tuple(read_vocabulary(path)))

    def decode(self, token_ids: Sequence[int]) -> str:
        result = []
        for token in token_ids:
            token = int(token)
            if token == BOS_EOS:
                break
            if not 0 <= token < len(self.words):
                raise ValueError(f"Invalid vocabulary index {token}")
            result.append(self.words[token])
        return " ".join(result)


def load_tag_embeddings(path: Path | str) -> Tensor:
    """The pinned concept embeddings [tags, 512] (COCO-400 tags, CLIP text) of a trusted pickle."""
    with Path(path).open("rb") as handle:
        words, embeddings = pickle.load(handle, encoding="bytes")
    tensor = torch.as_tensor(embeddings, dtype=torch.float32)
    if len(words) != len(tensor):
        raise ValueError("Expected one embedding row per official tag word")
    return tensor
