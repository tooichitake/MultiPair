"""The noun tagger behind the ViECap entities: the spaCy pipeline and its noun lemmas."""

from __future__ import annotations

import pytest

from caption_curation.data.viecap_nouns import (
    load_tagger,
    noun_lemmas,
    tag_captions,
    tagger_identity,
)
from fakes.paths import REPOSITORY
from fakes.viecap_data import FakeNlp, FakeToken

SPACY_MODEL = REPOSITORY / "models" / "spacy" / "en_core_web_sm"
NOUNS = ("woman", "room", "cat", "air", "conditioner", "baseball", "bat", "game", "man")


def lemmas(*captions: str) -> list[tuple[str, ...]]:
    return tag_captions(captions, FakeNlp(NOUNS))


def test_nouns_come_in_caption_order_as_lower_case_lemmas() -> None:
    assert lemmas("a woman in a room with a cat") == [("woman", "room", "cat")]
    assert lemmas("two cats and a man") == [("cat", "man")]  # NNS lemmatized
    assert lemmas("a quiet scene") == [()]


def test_every_noun_token_is_a_lemma_and_repeats_are_dropped() -> None:
    assert lemmas("an air conditioner near a cat and a cat") == [("air", "conditioner", "cat")]
    assert lemmas("baseball and a bat") == [("baseball", "bat")]


def test_empty_lemmas_are_not_nouns_and_white_space_inside_a_lemma_is_cleaned() -> None:
    doc = [FakeToken(0, "NN", ""), FakeToken(1, "NN", "cat"), FakeToken(2, "NN", "Ice  Cream")]
    assert noun_lemmas(doc) == ("cat", "ice_cream")


def test_the_tagger_names_its_versions() -> None:
    identity = tagger_identity(FakeNlp(NOUNS))
    assert identity["name"] == "spacy" and identity["model"] == ["en", "fake_sm", "1.0.0"]
    assert identity["version"]  # the installed spaCy


@pytest.mark.skipif(not SPACY_MODEL.is_dir(), reason="the spaCy model is not on this machine")
def test_the_pinned_spacy_pipeline_finds_the_figure_three_entities() -> None:
    nlp = load_tagger(SPACY_MODEL)
    assert "parser" not in nlp.pipe_names and "ner" not in nlp.pipe_names
    found = tag_captions(
        ["a woman in a room with a cat", "two men are riding horses on a beach", "a sunny day"],
        nlp,
        batch_size=2,
    )
    assert found[0] == ("woman", "room", "cat")
    assert found[1] == ("man", "horse", "beach")
    assert "day" in found[2]
    assert tagger_identity(nlp)["model"][1] == "core_web_sm"
