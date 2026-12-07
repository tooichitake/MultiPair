"""The vocabulary and tag assets."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.data.vocabulary import CaptionVocabulary, load_tag_embeddings
from caption_curation.utils.integrity import IntegrityError


def test_vocabulary_and_tag_assets(tmp_path: Path) -> None:
    path = tmp_path / "vocabulary.txt"
    path.write_text("UNK\na\ndog\n", encoding="utf-8")
    vocabulary = CaptionVocabulary.from_file(path)
    assert vocabulary.words == (".", "UNK", "a", "dog")
    assert vocabulary.decode([2, 3, 0, 1]) == "a dog"
    path.write_text("a\na\n", encoding="utf-8")
    with pytest.raises(IntegrityError):
        CaptionVocabulary.from_file(path)
    tags = tmp_path / "tags.pickle"
    with tags.open("wb") as stream:
        pickle.dump((["x", "y"], np.ones((2, 512), dtype=np.float32)), stream)
    embeddings = load_tag_embeddings(tags)
    assert embeddings.shape == (2, 512) and embeddings.dtype == torch.float32
