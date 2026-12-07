"""Extension tokens made for a source."""

from __future__ import annotations

import pytest


def test_the_extension_tokens_are_made_in_a_directory_with_spaces(tmp_path) -> None:
    """The Stanford tokenizer splits a file argument at spaces; the captions go in by stdin."""

    from caption_curation.ingest.extension_tokens import extension_token_arrays
    from caption_curation.utils.env import java_executable

    if java_executable() is None:
        pytest.skip("Java is not installed")
    vocabulary = tmp_path / "vocabulary.txt"
    vocabulary.write_text("\n".join(["UNK", "a", "dog", "man", "riding", "bike"]), encoding="utf-8")
    output = tmp_path / "a folder with spaces" / "tokens"
    captions = [
        {"caption_id": "caption:1", "text": "A dog."},
        {"caption_id": "caption:2", "text": "A man riding a bike!"},
    ]
    extension_token_arrays(output, captions, vocabulary, max_length=6)
    assert (output / "ptb-tokens.txt").read_text().split("\n")[:2] == [
        "a dog .",
        "a man riding a bike !",
    ]


def test_the_locked_sample_has_the_size_the_catalog_names(tmp_path) -> None:
    from caption_curation.ingest.extension_tokens import locked_extension_sample
    from caption_curation.utils.integrity import IntegrityError

    corpus = tmp_path / "captions.tsv"
    corpus.write_text("".join(f"caption {n}\turl\n" for n in range(50)), encoding="utf-8")
    captions, lock = locked_extension_sample(corpus, source="cc3m", count=7, seed=3)
    assert len(captions) == lock["count"] == 7
    assert lock["selected_source_rows"] == sorted(lock["selected_source_rows"])
    assert locked_extension_sample(corpus, source="cc3m", count=7, seed=3)[1] == lock
    with pytest.raises(IntegrityError, match="fewer than 60 valid captions"):
        locked_extension_sample(corpus, source="cc3m", count=60, seed=3)
