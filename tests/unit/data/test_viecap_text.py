"""The caption target, the GPT-2 tokenizer and the hard prompt of the ViECap captioner."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from caption_curation.data.viecap_text import (
    Gpt2Tokenizer,
    PromptPieces,
    build_prompt_ids,
    normalise_caption,
    prompt_text,
    scoring_text,
)
from caption_curation.data.viecap_vocabulary import load_vocabulary
from caption_curation.utils.integrity import IntegrityError
from fakes import viecap_release
from fakes.paths import REPOSITORY
from fakes.viecap_data import PieceTokenizer

SNAPSHOT = (
    REPOSITORY
    / "models/huggingface/models--openai-community--gpt2/snapshots"
    / "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
VOCABULARY_DIRECTORY = REPOSITORY / "data/raw/viecap_vocabulary"
NAMES = ("woman", "room", "cat", "air conditioner", "wood-burning stove", "t-shirt", "cd player")


def test_the_figure_three_prompt_after_masking_one_entity() -> None:
    vocabulary = ("woman", "room", "cat")
    assert prompt_text(vocabulary, [0, 1, 2]) == "There are woman, room, cat in image."
    assert prompt_text(vocabulary, [0, 2]) == "There are woman, cat in image."  # room masked
    assert prompt_text(vocabulary, []) == "There are something in image."


def assert_pieces_equal_the_whole(tokenizer, names, lists) -> None:
    pieces = PromptPieces.build(tokenizer, names)
    for entity_ids in lists:
        whole = tokenizer.encode([prompt_text(names, entity_ids)])[0]
        assert build_prompt_ids(pieces, entity_ids) == whole, entity_ids


def test_the_pieces_concatenate_to_the_tokenization_of_the_whole_prompt() -> None:
    lists = [[], [0], [3], [0, 1, 2], [3, 4], [4, 5, 6], [6, 0, 3], list(range(len(NAMES)))]
    assert_pieces_equal_the_whole(PieceTokenizer(), NAMES, lists)
    pieces = PromptPieces.build(PieceTokenizer(), NAMES)
    assert len(pieces.entities) == len(NAMES) and len(pieces.head) == 2  # "There", " are"
    assert len(pieces.nothing) == 1 and len(pieces.tail) == 3  # " something"; " in", " image", "."


@pytest.mark.skipif(
    not (SNAPSHOT.is_dir() and VOCABULARY_DIRECTORY.is_dir()),
    reason="the GPT-2 snapshot or the ViECap vocabulary files are not on this machine",
)
def test_the_real_tokenizer_agrees_for_every_entry_of_the_vgoi_vocabulary() -> None:
    tokenizer = Gpt2Tokenizer(SNAPSHOT)
    assert tokenizer.stop_ids == (13, 764) and len(tokenizer.identity) == 64
    names = load_vocabulary("vgoi", VOCABULARY_DIRECTORY)
    rng = random.Random(0)
    lists = [[index] for index in range(len(names))] + [[]]
    lists += [rng.sample(range(len(names)), rng.randint(2, 12)) for _ in range(300)]
    assert_pieces_equal_the_whole(tokenizer, names, lists)
    ids = tokenizer.encode([" A woman in a room."])[0]
    assert tokenizer.decode(ids) == " A woman in a room."


EDGE_CAPTIONS = [
    "a woman in a room with a cat",
    "  A BOY IS PLAYING BASEBALL.  ",
    "A BOY IS PLAYING BASEBALL",
    "A Baby giraffe standing against a wall.",
    "3 dogs .",
    "two DOGS",
    "what a day!",
    '"quoted"',
    "(in brackets)",
    "ends with a comma,",
    "x",
    "7",
]
RUNS = (REPOSITORY / "data").resolve().parent / "runs/paper-l6-r22"  # the main tree's run trees


def table_captions(source: str, count: int) -> list[str]:
    import json

    path = RUNS / source / "01_prepare/tables/captions.jsonl"
    if not path.is_file():
        pytest.skip(f"the {source} caption table is not on this machine")
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line)["text"] for _, line in zip(range(count), lines, strict=False)]


def release_normalised(tmp_path: Path, captions: list[str]) -> list[str]:
    import json

    path = tmp_path / "annotations.json"
    path.write_text(json.dumps({f"image{i}": [text] for i, text in enumerate(captions)}))
    return viecap_release.load_coco_captions(str(path))


def test_a_caption_is_normalised_as_the_release_loader_does(tmp_path: Path) -> None:
    expected = release_normalised(tmp_path, EDGE_CAPTIONS)
    assert [normalise_caption(text) for text in EDGE_CAPTIONS] == expected
    assert expected[0] == "A woman in a room with a cat."
    assert expected[1] == "A boy is playing baseball."  # all capitals: lower-cased first
    assert expected[4] == "3 dogs ." and expected[6] == "What a day!"  # a mark at the end stays
    with pytest.raises(IntegrityError):
        normalise_caption("  ")


@pytest.mark.parametrize("source", ["coco", "flickr30k"])
def test_the_normalisation_equals_the_release_loader_on_the_caption_tables(
    tmp_path: Path, source: str
) -> None:
    captions = table_captions(source, 3000)
    assert [normalise_caption(text) for text in captions] == release_normalised(tmp_path, captions)


@pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="the GPT-2 snapshot is not on this machine")
def test_the_normalised_coco_targets_teach_the_model_to_stop() -> None:
    """The pool captions of COCO have no period; the release's rule gives each one, so a stop
    token (13, or 764 after a space) ends at least 99 % of the training targets."""
    captions = table_captions("coco", 20000)
    tokenizer = Gpt2Tokenizer(SNAPSHOT)
    rows = tokenizer.encode([normalise_caption(text) for text in captions])
    stopping = sum(any(token in tokenizer.stop_ids for token in row) for row in rows)
    assert stopping / len(rows) >= 0.99
    assert sum(row[-1] in tokenizer.stop_ids for row in rows) / len(rows) >= 0.99
    raw = tokenizer.encode(captions)
    assert not any(
        token in tokenizer.stop_ids for row in raw for token in row
    )  # the raw ones do not


@pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="the GPT-2 snapshot is not on this machine")
def test_a_caption_is_encoded_as_the_release_does_without_space_or_end_token() -> None:
    """``CaptionsDataset.py`` encodes the normalised caption with ``tokenizer.encode(caption)``."""
    from transformers import AutoTokenizer

    release_tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    tokenizer = Gpt2Tokenizer(SNAPSHOT)
    captions = [normalise_caption(text) for text in EDGE_CAPTIONS]
    assert tokenizer.encode(captions) == [release_tokenizer.encode(text) for text in captions]
    assert tokenizer.decode(tokenizer.encode([captions[0]])[0]) == captions[0]
    assert tokenizer.encode(["A cat."])[0] != tokenizer.encode([" A cat."])[0]  # no leading space
    assert all(50256 not in row for row in tokenizer.encode(captions))  # no end token


@pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="the GPT-2 snapshot is not on this machine")
def test_the_prompt_is_the_one_of_the_release_with_the_real_tokenizer() -> None:
    """``compose_discrete_prompts`` of the release, run on the same tokenizer, for the prompts of
    the figure-3 example, a list that shows the order, and no entity."""
    from transformers import AutoTokenizer

    release_tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    tokenizer = Gpt2Tokenizer(SNAPSHOT)
    names = ("woman", "cat", "person", "dog", "park", "tv")
    for entity_ids in ([], [0], [0, 1], [2, 3, 4], [5, 1, 0, 4]):
        entities = [names[i] for i in entity_ids]
        release = viecap_release.compose_discrete_prompts(release_tokenizer, entities).tolist()
        assert build_prompt_ids(PromptPieces.build(tokenizer, names), entity_ids) == release
        assert release_tokenizer.decode(release) == prompt_text(names, entity_ids)
    assert prompt_text(names, []) == "There are something in image."


def test_a_missing_tokenizer_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError):
        Gpt2Tokenizer(tmp_path)


def test_scoring_text_lowercases_and_drops_one_final_period() -> None:
    assert scoring_text(" A woman in a room with a cat.") == "a woman in a room with a cat"
    assert scoring_text(" A dog . ") == "a dog"
    assert scoring_text(" Two dogs") == "two dogs" and scoring_text("") == ""
    # a decoded line break, vertical tab or form feed (GPT-2 ids 201, 199, 200) is one blank
    assert scoring_text("A dog\r\nrunning\x0bon\x0cgrass  .") == "a dog running on grass"
    assert scoring_text("\r\n a  dog\t.") == "a dog"
