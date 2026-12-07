"""The ViECap training batch: the entity masks, the hard prompt, the padding and the image rows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from caption_curation.data.viecap_arrays import PADDING
from caption_curation.data.viecap_text import PromptPieces, build_prompt_ids, prompt_text
from caption_curation.training.viecap_batches import ViecapBatchAssembler, mask_stream
from fakes.fit import CAPTIONS
from fakes.vectors import features
from fakes.viecap_data import PieceTokenizer
from fakes.viecap_fit import (
    MAX_TOKENS,
    toy_arrays,
    toy_assembler,
    toy_viecap_config,
)
from fakes.viecap_model import TOY_ENTITIES, TOY_PIECES

ROWS = np.arange(CAPTIONS)


def test_the_masks_of_a_step_are_a_function_of_the_seed_and_the_step_only() -> None:
    first = toy_assembler(seed=7)
    kept = {step: first.kept_entities(step, ROWS) for step in (5, 3, 9)}
    second = toy_assembler(seed=7)  # another object, the steps asked in another order
    for step in (9, 3, 5):
        assert second.kept_entities(step, ROWS) == kept[step]
    assert first.kept_entities(5, ROWS) == kept[5]  # asking again changes nothing
    assert kept[3] != kept[5] != kept[9]
    assert toy_assembler(seed=8).kept_entities(5, ROWS) != kept[5]


def test_the_batch_of_a_step_is_bit_identical_whatever_was_assembled_before() -> None:
    images = np.arange(CAPTIONS) % 15
    fresh = toy_assembler().assemble(11, ROWS, images)
    used = toy_assembler()
    for step in range(11):
        used.assemble(step, ROWS, images)
    again = used.assemble(11, ROWS, images)
    assert fresh.keys() == again.keys()
    assert all(torch.equal(fresh[name], again[name]) for name in fresh)


def test_a_mask_stream_is_keyed_by_sha256_of_seed_and_step() -> None:
    import hashlib

    digest = hashlib.sha256(b"viecap-mask/1234/77").digest()
    expected = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))
    assert np.array_equal(mask_stream(1234, 77).random(5), expected.random(5))


def test_every_entity_is_dropped_on_its_own_with_the_mask_probability() -> None:
    arrays = toy_arrays()
    assembler = toy_assembler()
    total = dropped = 0
    for step in range(400):
        kept = assembler.kept_entities(step, ROWS)
        for row, entities in enumerate(kept):
            count = int(arrays.entity_count[row])
            original = arrays.entity_ids[row, :count].tolist()
            assert all(entity in original for entity in entities)
            assert entities == [entity for entity in original if entity in entities]  # order kept
            total += count
            dropped += count - len(entities)
    assert dropped / total == pytest.approx(0.4, abs=0.02)


def test_a_probability_of_zero_keeps_every_entity_and_one_drops_all_of_them() -> None:
    arrays = toy_arrays()
    everything = [arrays.entity_ids[r, : arrays.entity_count[r]].tolist() for r in ROWS]
    assert toy_assembler(mask_probability=0.0).kept_entities(3, ROWS) == everything
    assert toy_assembler(mask_probability=1.0).kept_entities(3, ROWS) == [[] for _ in ROWS]


def test_the_draws_of_a_row_do_not_depend_on_the_entities_of_the_other_rows() -> None:
    arrays = toy_arrays()
    others = np.arange(CAPTIONS) != 1  # row 1 has every entity slot filled
    emptied = replace(
        arrays,
        entity_count=np.where(others, 0, arrays.entity_count).astype(np.int8),
        entity_ids=np.where(others[:, None], PADDING, arrays.entity_ids),
    )
    config = toy_viecap_config()
    full = ViecapBatchAssembler(arrays, TOY_PIECES, features(15), config, seed=3)
    sparse = ViecapBatchAssembler(emptied, TOY_PIECES, features(15), config, seed=3)
    for step in range(20):
        kept = sparse.kept_entities(step, ROWS)
        assert kept[1] == full.kept_entities(step, ROWS)[1]
        assert all(entities == [] for row, entities in enumerate(kept) if row != 1)


def test_the_hard_prompt_lists_the_kept_entities_and_an_empty_one_has_no_list() -> None:
    assembler = toy_assembler(mask_probability=0.0)
    batch = assembler.assemble(0, ROWS, ROWS)
    arrays = toy_arrays()
    for row in ROWS:
        count = int(arrays.entity_count[row])
        expected = build_prompt_ids(TOY_PIECES, [int(i) for i in arrays.entity_ids[row, :count]])
        assert batch["prompt_ids"][row][batch["prompt_mask"][row]].tolist() == expected
    empty = toy_assembler(mask_probability=1.0).assemble(0, ROWS, ROWS)
    for row in ROWS:  # "There are something in image."
        assert empty["prompt_ids"][row][empty["prompt_mask"][row]].tolist() == [2, 3, 9, 4, 5, 6]


def test_the_prompt_of_a_batch_row_is_the_tokenization_of_the_prompt_string() -> None:
    """The figure-3 example of the paper: the entities that stay after the masking give "There are
    woman, cat in image."; the pieces of a GPT-2-like tokenizer concatenate to the whole."""
    tokenizer = PieceTokenizer()
    table = ("woman", "room", "cat", "air conditioner", "dog", "table")
    assert prompt_text(table, [0, 2]) == "There are woman, cat in image."
    assert prompt_text(table, []) == "There are something in image."
    arrays = replace(toy_arrays(), entity_table=table)
    assembler = ViecapBatchAssembler(
        arrays, PromptPieces.build(tokenizer, table), features(15), toy_viecap_config(), seed=2
    )
    for step in range(25):
        batch = assembler.assemble(step, ROWS, ROWS)
        for row, kept in enumerate(assembler.kept_entities(step, ROWS)):
            ids = batch["prompt_ids"][row][batch["prompt_mask"][row]].tolist()
            assert ids == tokenizer.encode([prompt_text(table, kept)])[0]


def test_prompts_and_captions_are_right_padded_to_the_longest_row_of_the_batch() -> None:
    arrays = toy_arrays()
    batch = toy_assembler().assemble(2, ROWS, ROWS)
    assert set(batch) == {
        "image_global",
        "prompt_ids",
        "prompt_mask",
        "caption_ids",
        "caption_mask",
    }
    for name in ("prompt_ids", "caption_ids"):
        assert batch[name].dtype == torch.int64
    for name in ("prompt_mask", "caption_mask"):
        assert batch[name].dtype == torch.bool
    lengths = batch["prompt_mask"].sum(dim=1)
    assert batch["prompt_ids"].shape[1] == int(lengths.max())
    assert batch["caption_ids"].shape[1] == int(arrays.caption_length.max()) <= MAX_TOKENS
    for row in ROWS:
        for ids, mask in (("prompt_ids", "prompt_mask"), ("caption_ids", "caption_mask")):
            flags = batch[mask][row].tolist()
            assert flags == sorted(flags, reverse=True)  # true then false: padding on the right
            assert (batch[ids][row][~batch[mask][row]] == -1).all()
        length = int(arrays.caption_length[row])
        assert batch["caption_mask"][row].sum() == length
        assert (
            batch["caption_ids"][row][:length].tolist() == arrays.caption_ids[row, :length].tolist()
        )


def test_the_image_rows_are_float32_unit_vectors_of_the_requested_rows() -> None:
    source = features(15)
    assembler = ViecapBatchAssembler(toy_arrays(), TOY_PIECES, source, toy_viecap_config(), seed=1)
    rows = np.asarray([14, 0, 7, 7])
    batch = assembler.assemble(0, ROWS[:4], rows)
    images = batch["image_global"]
    assert images.dtype == torch.float32 and images.shape == (4, 512)
    assert torch.allclose(images.norm(dim=1), torch.ones(4), atol=1e-6)
    stored = source.take(rows).astype(np.float32)
    expected = stored / np.linalg.norm(stored, axis=1, keepdims=True)
    assert np.allclose(images.numpy(), expected, atol=1e-6)


def test_only_the_global_vectors_are_read_never_the_patches() -> None:
    class Recorder:
        def __init__(self) -> None:
            self.taken: list[list[int]] = []
            self.rows = features(15)

        def take(self, rows):
            self.taken.append(list(map(int, rows)))
            return self.rows.take(rows)

    recorder = Recorder()  # an object with nothing but ``take``: a patch array could not be read
    assembler = ViecapBatchAssembler(
        toy_arrays(), TOY_PIECES, recorder, toy_viecap_config(), seed=1
    )
    assembler.assemble(0, ROWS[:3], np.asarray([4, 5, 6]))
    assert recorder.taken == [[4, 5, 6]]


def test_arrays_of_other_widths_than_the_configuration_are_refused() -> None:
    from caption_curation.utils.integrity import IntegrityError

    with pytest.raises(IntegrityError, match="widths"):
        ViecapBatchAssembler(
            toy_arrays(),
            TOY_PIECES,
            features(15),
            toy_viecap_config(max_entities=TOY_ENTITIES),
            seed=1,
        )
    with pytest.raises(IntegrityError, match="as many image rows"):
        toy_assembler().assemble(0, ROWS[:3], ROWS[:2])


def test_a_batch_is_what_the_model_trains_on() -> None:
    from fakes.viecap_model import tiny_model

    batch = toy_assembler().assemble(0, ROWS[:6], ROWS[:6])
    loss = tiny_model().forward_loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.detach()) > 0.0


def test_a_person_listed_twice_is_one_entity_kept_when_either_entry_survives() -> None:
    arrays = toy_arrays()
    arrays.entity_ids[2, :4] = (3, 1, 3, 5)  # "person" (3) twice, as two person words give
    arrays.entity_count[2] = 4
    assembler = ViecapBatchAssembler(
        arrays, TOY_PIECES, features(15), toy_viecap_config(), seed=1234
    )
    seen = set()
    for step in range(300):
        kept = assembler.kept_entities(step, np.array([2]))[0]
        dropped = mask_stream(1234, step).random((1, toy_arrays().entity_ids.shape[1])) < 0.4
        survivors = [
            entity for entity, gone in zip((3, 1, 3, 5), dropped[0], strict=False) if not gone
        ]
        assert kept == list(dict.fromkeys(survivors))  # each entity once, at its first survivor
        seen.add(3 in kept)
    assert seen == {True, False}
    kept_share = np.mean([3 in assembler.kept_entities(s, np.array([2]))[0] for s in range(2000)])
    assert kept_share == pytest.approx(1 - 0.4**2, abs=0.03)  # either of two draws survives
