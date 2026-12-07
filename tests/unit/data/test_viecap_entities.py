"""The release's training filter of the entities of a caption, against a verbatim copy of its code
(``entities_process``, ``parse_entities``, ``load_stopwords`` in ``fakes.viecap_release``), and the
entity table of a caption table."""

from __future__ import annotations

import json
from argparse import Namespace

import numpy as np
import pytest

from caption_curation.data.viecap_entities import (
    PEOPLE_WORDS,
    PERSON,
    lemma_table,
    release_entities,
)
from caption_curation.data.viecap_stopwords import STOPWORDS
from caption_curation.data.viecap_text import PromptPieces, build_prompt_ids, prompt_text
from caption_curation.data.viecap_vocabulary import load_vocabulary
from fakes import viecap_release
from fakes.paths import REPOSITORY
from fakes.viecap_data import PieceTokenizer

OBJECTS = frozenset({"dog", "cat", "ball", "park", "side", "tree", "bed", "x", "tv", "table"})
PEOPLE = [
    "people", "person", "man", "men", "woman", "women", "adult", "boy", "girl", "kid", "children",
    "child", "baby", "guy", "player", "male", "female", "worker",
]  # fmt: skip
REAL = REPOSITORY / "data" / "raw" / "viecap_vocabulary"


def release_filter(lemmas, objects, *, max_entities: int, prob: float = 0.0) -> list[str]:
    """``entities_process`` of the release with the mask probability ``prob`` (0: none dropped)."""
    args = Namespace(max_num_of_entities=max_entities, random_mask=True, prob_of_random_mask=prob)
    return viecap_release.entities_process(
        args, list(lemmas), viecap_release.load_stopwords(), PEOPLE, sorted(objects)
    )


def test_the_stop_words_and_the_people_words_are_the_releases() -> None:
    assert sorted(STOPWORDS) == viecap_release.load_stopwords()
    assert frozenset(PEOPLE) == PEOPLE_WORDS and PERSON == "person"


def test_the_filter_is_the_release_filter_on_random_captions() -> None:
    rng = np.random.default_rng(0)
    pool = [*OBJECTS, *PEOPLE, "the", "a", "side", "photo", "background", "zebra", "toy", "x"]
    cut = 0
    for _ in range(400):
        count = int(rng.integers(0, 15))
        lemmas = list(dict.fromkeys(rng.choice(pool, count)))
        for max_entities in (5, 10):
            ours = release_entities(lemmas, OBJECTS, max_entities=max_entities)
            assert list(ours) == release_filter(lemmas, OBJECTS, max_entities=max_entities)
            cut += len(lemmas) > max_entities
    assert cut > 50  # the first ten are looked at, whatever follows is not


def test_the_rules_one_by_one() -> None:
    f = lambda *lemmas: release_entities(lemmas, OBJECTS, max_entities=10)  # noqa: E731
    assert f("man", "dog", "woman") == ("person", "dog", "person")  # each person word is an entry
    assert f("zebra", "dog") == ("dog",)  # not a Visual Genome object
    assert f("side", "dog") == ("dog",)  # an object and a stop word
    assert f("x", "dog") == ("dog",)  # a single character
    assert f("person", "people") == ("person", "person")  # no object entry needed
    assert f() == ()
    assert release_entities(["dog"] * 3, OBJECTS, max_entities=2) == ("dog", "dog")  # cut at 2


def test_what_the_release_does_after_the_filter_is_the_mask_and_a_set() -> None:
    """The release drops each filtered entity with probability p and de-duplicates (a set); ours
    does both at the training step (``training.viecap_batches``). With p = 1 nothing is left."""
    lemmas = ["man", "dog", "woman"]
    assert release_filter(lemmas, OBJECTS, max_entities=10, prob=1.0) == []
    kept = viecap_release.parse_entities(
        Namespace(max_num_of_entities=10, random_mask=True, prob_of_random_mask=0.0),
        _Tokenizer(),
        [lemmas],
        viecap_release.load_stopwords(),
        PEOPLE,
        sorted(OBJECTS),
    )
    assert len(kept) == 1  # one prompt for one caption; its person entries were merged by the set


class _Tokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(text)]


@pytest.mark.skipif(not REAL.is_dir(), reason="the ViECap vocabulary files are not on this machine")
def test_the_converted_visual_genome_list_is_what_the_release_loads_and_keeps_its_hash() -> None:
    objects = load_vocabulary("vg_objects", REAL)
    assert list(objects) == sorted(objects) and len(objects) == 17069
    assert {"dog", "tv", "table", "person"} <= set(objects)
    assert json.loads((REAL / "SOURCES.json").read_text())["members"][
        "viecap_release_visual_genome_objects.json"
    ]["count"] == len(objects)


def test_the_figure_three_prompt_with_the_room_masked() -> None:
    table, (entities,) = lemma_table([["woman", "room", "cat"]])
    assert [table[entity] for entity in entities] == ["woman", "room", "cat"]  # caption order
    kept = [entity for entity in entities if table[entity] != "room"]  # the mask drops "room"
    assert prompt_text(table, kept) == "There are woman, cat in image."
    pieces = PromptPieces.build(PieceTokenizer(), table)
    whole = PieceTokenizer().encode(["There are woman, cat in image."])[0]
    assert build_prompt_ids(pieces, kept) == whole


def test_the_lemma_table_orders_by_caption_count_then_alphabet() -> None:
    table, ids = lemma_table([["dog", "cat"], ["cat"], [], ["bird", "cat", "dog"], ["ant"]])
    assert table == ("cat", "dog", "ant", "bird")  # cat 3, dog 2, then the single ones a-z
    assert ids == [[1, 0], [0], [], [3, 0, 1], [2]]
    assert lemma_table([[], []]) == ((), [[], []])


def test_an_entity_listed_twice_keeps_both_indices_and_counts_the_caption_once() -> None:
    table, ids = lemma_table([["person", "dog", "person"], ["dog"], ["cat", "dog"]])
    assert table == ("dog", "cat", "person")  # dog 3 captions; cat and person one each
    assert ids == [[2, 0, 2], [0], [1, 0]]
