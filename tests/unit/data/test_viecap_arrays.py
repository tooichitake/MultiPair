"""The cached caption arrays of the ViECap captioner."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.config.viecap import ViecapConfig
from caption_curation.data.viecap_arrays import (
    ARRAY_NAMES,
    build_viecap_arrays,
    caption_token_limit,
    encode_captions,
    pack_entities,
)
from caption_curation.data.viecap_text import (
    PromptPieces,
    build_prompt_ids,
    normalise_caption,
    prompt_text,
)
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import write_jsonl
from fakes.viecap_data import FakeNlp, PieceTokenizer

NOUNS = (
    "cat",
    "dog",
    "table",
    "air",
    "conditioner",
    "mat",
    "hat",
    "bed",
    "man",
    "woman",
    "baby",
    "side",
    "toy",
)
# The Visual Genome objects of the filter: "air" and "toy" are no object, "side" is one and a stop
# word, "man", "woman" and "baby" are person words (they need no entry).
OBJECTS = ("bed", "cat", "conditioner", "dog", "hat", "mat", "side", "table")
CAPTIONS = [
    "a cat sits on a mat",  # cat, mat
    "two dogs and a cat",  # dog, cat
    "an air conditioner over a bed",  # air (no object), conditioner, bed
    "nothing to see",  # none
    "a cat a dog a table a cat a dog",  # cat, dog, table
    "a man and a woman with a hat",  # man, woman, hat: person twice
    "a cat on the side of a bed",  # cat, side (a stop word), bed
    "a baby with a toy",  # baby (a person), toy (no object)
]
CONFIG = ViecapConfig(max_entities=3)


def write_captions(path: Path, captions: list[str] = CAPTIONS) -> Path:
    write_jsonl(path, ({"caption_id": f"c{i}", "text": text} for i, text in enumerate(captions)))
    return path


def build(tmp_path: Path, **overrides):
    parameters = {
        "config": CONFIG,
        "captions": CAPTIONS,
        "nlp": FakeNlp(NOUNS),
        "objects": OBJECTS,
    } | overrides
    path = write_captions(tmp_path / "captions.jsonl", parameters["captions"])
    return build_viecap_arrays(
        path,
        parameters["nlp"],
        PieceTokenizer(),
        parameters["config"],
        objects=parameters["objects"],
        cache_directory=tmp_path / "cache",
    )


def test_shapes_dtypes_and_padding(tmp_path: Path) -> None:
    arrays = build(tmp_path)
    tokens = PieceTokenizer().encode([normalise_caption(text) for text in CAPTIONS])
    limit = caption_token_limit([len(row) for row in tokens])
    assert limit == max(len(row) for row in tokens) == 11  # mean + 10 std is above the longest
    assert len(arrays) == 8
    assert arrays.caption_ids.shape == (8, limit) and arrays.caption_ids.dtype == np.int32
    assert arrays.caption_length.dtype == np.int16 and arrays.entity_count.dtype == np.int8
    assert arrays.entity_ids.shape == (8, 3) and arrays.entity_ids.dtype == np.int32
    for row in range(8):
        length = arrays.caption_length[row]
        assert (arrays.caption_ids[row, length:] == -1).all()
        assert (arrays.caption_ids[row, :length] >= 0).all()
        # the release's normalised caption, no leading space, no end token
        assert arrays.caption_ids[row, :length].tolist() == tokens[row][:limit]
    assert arrays.caption_length[0] == 7  # "A cat sits on a mat.": six pieces and the period
    assert arrays.record["max_caption_tokens"] == limit and arrays.record["share_caption_cut"] == 0


def test_the_entities_are_what_the_release_filter_leaves_of_the_nouns(tmp_path: Path) -> None:
    arrays = build(tmp_path)
    # by number of captions (cat 4, then bed, dog and person 2 each), then alphabetical
    assert arrays.entity_table == (
        "cat",
        "bed",
        "dog",
        "person",
        "conditioner",
        "hat",
        "mat",
        "table",
    )
    assert arrays.entity_ids.tolist() == [
        [0, 6, -1],  # cat, mat
        [2, 0, -1],  # dog, cat
        [4, 1, -1],  # "air" is no Visual Genome object; conditioner, bed
        [-1, -1, -1],
        [0, 2, 7],  # cat, dog, table
        [3, 3, 5],  # man and woman are "person" twice, then hat
        [0, 1, -1],  # "side" is a stop word
        [3, -1, -1],  # baby is a person; "toy" is no object
    ]
    assert arrays.entity_count.tolist() == [2, 2, 2, 0, 3, 3, 2, 1]
    record = arrays.record
    assert record["entity_table_size"] == 8 and record["distinct_entries_used"] == 8
    assert record["mean_nouns"] == pytest.approx((2 + 2 + 3 + 0 + 3 + 3 + 3 + 2) / 8)
    assert record["mean_entities"] == pytest.approx((2 + 2 + 2 + 0 + 3 + 3 + 2 + 1) / 8)
    assert record["share_nouns_cut"] == 0.0 and record["share_without_entity"] == 0.125
    assert "first occurrence" in record["entity_order"]


def test_only_the_first_nouns_are_looked_at_before_the_filter(tmp_path: Path) -> None:
    arrays = build(tmp_path, config=replace(CONFIG, max_entities=2))
    # "an air conditioner over a bed": the first two nouns are air (no object) and conditioner;
    # the bed is cut before the filter although it would pass it
    row = arrays.entity_ids[2]
    assert [arrays.entity_table[i] for i in row if i >= 0] == ["conditioner"]
    # "a man and a woman with a hat": person, person; the hat is cut
    assert [arrays.entity_table[i] for i in arrays.entity_ids[5] if i >= 0] == ["person", "person"]
    assert arrays.record["share_nouns_cut"] == pytest.approx(4 / 8)  # rows 2, 4, 5 and 6 have three


def test_the_entity_table_carries_the_pieces_of_its_names(tmp_path: Path) -> None:
    tokenizer = PieceTokenizer()
    arrays = build(tmp_path)
    expected = tokenizer.encode([f" {name}" for name in arrays.entity_table])
    rows = [[int(i) for i in row if i >= 0] for row in arrays.entity_piece_ids]
    assert rows == expected and arrays.entity_piece_ids.dtype == np.int32
    pieces = arrays.prompt_pieces(tokenizer)
    assert pieces == PromptPieces.build(tokenizer, arrays.entity_table)
    entity_ids = [int(i) for i in arrays.entity_ids[4] if i >= 0]
    whole = tokenizer.encode([prompt_text(arrays.entity_table, entity_ids)])[0]
    assert build_prompt_ids(pieces, entity_ids) == whole


def test_the_longest_caption_is_the_release_rule_of_the_token_lengths() -> None:
    """``min(int(mean + 10 * std), max)`` with torch's float32 mean and unbiased standard
    deviation, as ``CaptionsDataset.py`` computes ``max_length_per_caption``."""
    assert caption_token_limit([5] * 200 + [400]) == 285  # int(6.97 + 10 * 27.9) < 400
    assert caption_token_limit([3, 9, 12]) == 12  # the longest caption is below mean + 10 * std
    assert caption_token_limit([7]) == 7 and caption_token_limit([4, 4, 4]) == 4
    lengths = torch.tensor([6, 7, 7, 8, 30], dtype=torch.float32)  # the release's own lines
    release = min(int(lengths.mean() + 10 * lengths.std()), int(lengths.max()))
    assert caption_token_limit([6, 7, 7, 8, 30]) == release == 30


def test_a_long_caption_is_cut_to_the_limit_and_nothing_is_appended() -> None:
    long_caption = "a" + " b" * 399  # 401 pieces once normalised ("A ... b.")
    texts = ["a b c"] * 200 + [long_caption]
    ids, length, statistics = encode_captions(texts, PieceTokenizer())
    assert statistics["max_caption_tokens"] == 285 and ids.shape == (201, 285)
    assert length[:200].tolist() == [4] * 200 and length[200] == 285  # "A b c."
    assert (ids[200] >= 0).all() and (ids[0, 4:] == -1).all()  # cut, no end token
    assert ids[200].tolist() == PieceTokenizer().encode([normalise_caption(long_caption)])[0][:285]
    assert statistics["caption_tokens_max"] == 401
    assert statistics["share_caption_cut"] == pytest.approx(1 / 201)


def test_a_caption_without_a_token_is_refused() -> None:
    with pytest.raises(IntegrityError):
        encode_captions(["a cat", ""], PieceTokenizer())


def test_pack_entities_pads_and_cuts() -> None:
    ids, count = pack_entities([[5, 6], [], [2]], 2)
    assert ids.tolist() == [[5, 6], [-1, -1], [2, -1]] and count.tolist() == [2, 0, 1]
    with pytest.raises(IntegrityError):
        pack_entities([[5, 6, 7]], 2)  # the filter cuts at the width; a longer row is a bug


def test_the_record_carries_the_statistics(tmp_path: Path) -> None:
    record = build(tmp_path).record
    assert record["num_captions"] == 8 and record["parser"]["name"] == "spacy"
    assert record["caption_tokens_max"] == 11 and record["caption_tokens_mean"] == 7.375
    assert record["share_without_entity"] == pytest.approx(1 / 8)
    assert record["share_nouns_cut"] == 0.0 and record["max_entities"] == 3
    assert record["distinct_entries_used"] == 8
    assert record["top_entities"][0] == ["cat", 4]
    assert set(record["seconds"]) == {"parse", "filter", "tokenize"}


def test_the_second_build_reads_the_cache_and_never_parses(tmp_path: Path) -> None:
    first = build(tmp_path)
    nlp = FakeNlp(NOUNS)
    second = build(tmp_path, nlp=nlp)
    assert nlp.calls == 0 and second.identity == first.identity
    assert second.directory == first.directory and second.record == first.record
    assert second.entity_table == first.entity_table
    for name in ARRAY_NAMES:
        assert np.array_equal(getattr(first, name), getattr(second, name))


def test_another_width_reuses_the_noun_lemmas_of_the_tagger(tmp_path: Path) -> None:
    first = build(tmp_path)
    nlp = FakeNlp(NOUNS)
    other = build(tmp_path, config=replace(CONFIG, max_entities=4), nlp=nlp)
    assert nlp.calls == 0 and other.identity != first.identity
    assert "parse" not in other.record["seconds"]  # the lemmas came from the cache


def test_every_input_of_the_arrays_changes_the_identity(tmp_path: Path) -> None:
    base = build(tmp_path).identity
    assert build(tmp_path, captions=[*CAPTIONS[:-1], "a cat"]).identity != base
    assert build(tmp_path, config=replace(CONFIG, max_entities=4)).identity != base
    assert build(tmp_path, objects=(*OBJECTS, "toy")).identity != base  # another filter vocabulary
    assert build(tmp_path, config=replace(CONFIG, mask_probability=0.1)).identity == base
    other = FakeNlp(NOUNS)
    other.meta = {**other.meta, "version": "2.0.0"}
    assert build(tmp_path, nlp=other).identity != base


def test_a_damaged_cache_is_refused(tmp_path: Path) -> None:
    arrays = build(tmp_path)
    np.save(arrays.directory / "entity_count.npy", np.zeros(3, dtype=np.int8))
    with pytest.raises(IntegrityError):
        build(tmp_path)


def test_a_changed_entity_table_is_refused(tmp_path: Path) -> None:
    arrays = build(tmp_path)
    (arrays.directory / "entity_table.json").write_text('["cat"]', encoding="utf-8")
    with pytest.raises(IntegrityError):
        build(tmp_path)


def test_a_caption_table_without_captions_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError):
        build(tmp_path, captions=[])
