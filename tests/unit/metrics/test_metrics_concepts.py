"""The concept-coverage metrics on small catalogs whose numbers can be counted by hand."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from caption_curation.metrics.concepts import (
    FREQUENCY_STRATA,
    TermMatrix,
    TrainingVocabulary,
    caption_concepts,
    content_words,
    frequency_bins,
    gender_mentions,
    is_content_word,
    mentioned_objects,
    normalized_caption,
    object_mentions,
    words,
)
from caption_curation.metrics.word_lists import (
    COCO_CATEGORIES,
    MULTI_WORD_PHRASES,
    SYNONYM_TO_CATEGORY,
)
from fakes.frequency import frequency_bin


def test_word_helpers():
    assert words("A Dog, 2 cats!") == ["a", "dog", "cats"]
    assert is_content_word("dog") and not is_content_word("the") and not is_content_word("x")
    assert content_words("A dog on the red couch, a dog") == ["dog", "red", "couch", "dog"]
    assert normalized_caption("  A Dog,   on a couch. ") == "a dog on a couch"


def test_training_vocabulary_counts_each_caption_once():
    vocabulary = TrainingVocabulary.from_texts(["a dog and a dog", "a dog on grass", "red kite"])
    assert vocabulary.captions == 3
    assert vocabulary.frequency("dog") == 2
    assert vocabulary.frequency("missing") == 0
    assert vocabulary.surprisal("dog") == pytest.approx(-np.log(2 / 3))
    assert vocabulary.surprisal("missing") == pytest.approx(-np.log(1 / 3))
    assert "red kite" in vocabulary.normalized_captions
    assert {w for w, n in vocabulary.document_frequency.items() if n <= 1} == {
        "grass",
        "red",
        "kite",
    }


def test_mentioned_objects_rules():
    assert len(COCO_CATEGORIES) == 80
    assert mentioned_objects("A man eats a hot dog at the dining table") == {
        "person",
        "hot dog",
        "dining table",
    }
    assert mentioned_objects("a bat flies at night") == set()
    assert mentioned_objects("a boy swings a baseball bat") == {"person", "baseball bat"}
    assert mentioned_objects("a mouse in the grass") == set()
    assert mentioned_objects("a mouse next to a keyboard") == {"mouse", "keyboard"}
    assert mentioned_objects("the person's umbrella") == {"person", "umbrella"}


def _mentioned_objects_before_the_offsets(text: str) -> set[str]:
    """``mentioned_objects`` as it was written before ``object_mentions`` gave the offsets."""
    import re

    text = " " + text.lower() + " "
    for phrase in MULTI_WORD_PHRASES:
        text = text.replace(" " + phrase + " ", " " + phrase.replace(" ", "_") + " ")
    found = set()
    for token in re.findall(r"[a-z_']+", text):
        category = SYNONYM_TO_CATEGORY.get(token)
        if category is None:
            continue
        if token in ("bat", "bats") and "baseball" not in text:
            continue
        if token == "mouse" and not any(cue in text for cue in ("computer", "keyboard", "laptop")):
            continue
        found.add(category)
    return found


def test_object_mentions_give_the_words_and_the_set_of_categories_is_what_it_was():
    text = "A man eats a Hot Dog next to the dining table, a bus and another bus"
    spans = object_mentions(text)
    assert [(text.lower()[start:end], category) for start, end, category in spans] == [
        ("man", "person"),
        ("hot dog", "hot dog"),
        ("table", "dining table"),
        ("bus", "bus"),
        ("bus", "bus"),
    ]
    assert object_mentions("a boy swings a baseball bat")[-1][2] == "baseball bat"
    assert object_mentions("a bat flies at night") == []
    # the categories are what ``mentioned_objects`` always returned, over every synonym in several
    # sentences (with the words that switch "bat" and "mouse" on and off)
    sentences = []
    for word in SYNONYM_TO_CATEGORY:
        phrase = word.replace("_", " ")
        sentences += [
            f"a {phrase} on the table",
            f"{phrase.upper()}, and a {phrase}.",
            f"a baseball {phrase} next to a computer {phrase}",
            f"the person's {phrase}",
        ]
    for sentence in sentences:
        assert mentioned_objects(sentence) == _mentioned_objects_before_the_offsets(sentence)
        assert {category for _, _, category in object_mentions(sentence)} == (
            _mentioned_objects_before_the_offsets(sentence)
        )


def test_gender_mentions():
    assert gender_mentions("A man and his dog") == (True, False)
    assert gender_mentions("a woman and a man") == (True, True)
    assert gender_mentions("a person") == (False, False)


@dataclass
class Token:
    text: str
    pos_: str
    dep_: str = ""
    lemma_: str = ""
    is_stop: bool = False
    children: list = field(default_factory=list)

    def __post_init__(self):
        self.lemma_ = self.lemma_ or self.text


def test_caption_concepts_rules():
    brown = Token("brown", "ADJ", "amod")
    two = Token("two", "NUM", "nummod")
    couch = Token("couch", "NOUN", "pobj")
    on = Token("on", "ADP", "prep", children=[couch])
    dogs = Token("dogs", "NOUN", "nsubj", lemma_="dog", children=[brown, two, on])
    ball = Token("ball", "NOUN", "dobj")
    chase = Token("chase", "VERB", children=[dogs, ball])
    concepts = caption_concepts([brown, two, dogs, on, couch, chase, ball])
    assert concepts == (
        "attribute|brown|dog",
        "count|two|dog",
        "object|ball",
        "object|couch",
        "object|dog",
        "relation|dog|chase|ball",
        "relation|dog|on|couch",
    )


def test_frequency_bins_match_scalar_rule():
    counts = np.arange(1, 260)
    expected = [FREQUENCY_STRATA.index(frequency_bin(int(c))) for c in counts]
    assert frequency_bins(counts).tolist() == expected


def test_term_matrix_build_and_counts():
    matrix = TermMatrix.build(
        [["object|dog", "object|dog", "object|couch"], [], ["attribute|red|kite", "object|dog"]]
    )
    assert matrix.rows == 3
    assert matrix.row(0) == ["object|dog", "object|couch"]
    assert matrix.row(1) == []
    assert matrix.indptr.tolist() == [0, 2, 2, 4]
    assert dict(zip(matrix.terms, matrix.document_frequency().tolist(), strict=True)) == {
        "object|dog": 2,
        "object|couch": 1,
        "attribute|red|kite": 1,
    }
    kept = matrix.document_frequency(np.asarray([False, True, True]))
    assert kept.tolist() == [1, 0, 1]
    weighted = matrix.document_frequency(np.asarray([2.0, 0.0, 0.5]))
    assert weighted.tolist() == pytest.approx([2.5, 2.0, 0.5])
    kinds, kind_of = matrix.kinds
    assert kinds == ("attribute", "object")
    assert kind_of.tolist() == [1, 1, 0]
    assert matrix.kinds is matrix.kinds  # computed once per matrix
    assert matrix.document_frequency() is matrix.document_frequency()
    assert not matrix.document_frequency().flags.writeable
    with pytest.raises(ValueError):
        matrix.document_frequency(np.ones(2, dtype=bool))


def test_term_matrix_from_words_and_fixed_vocabulary():
    matrix = TermMatrix.from_words(["a dog and a dog", "a red kite"])
    assert matrix.terms == ("dog", "red", "kite")
    extended = TermMatrix.build([["kite", "new"]], terms=matrix.terms)
    assert extended.terms == ("dog", "red", "kite", "new")
    assert extended.row(0) == ["kite", "new"]
