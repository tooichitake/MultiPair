"""The ViECap decode: retrieval per benchmark, the hard prompt, the search and the records."""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest
import torch

from caption_curation.config.viecap import RetrievalEntry
from caption_curation.data.viecap_text import PromptPieces, scoring_text
from caption_curation.models.viecap_decoding import SearchResult
from caption_curation.training import viecap_decoder
from caption_curation.training.viecap_decoder import EntityVocabulary, ViecapDecoder
from fakes.vectors import unit_rows
from fakes.viecap_model import (
    COCO,
    PERIOD,
    SPACED_PERIOD,
    STOP_TOKENS,
    TINY,
    TOY_PIECES,
    VGOI,
    decode,
    tiny_model,
    toy_decode,
    toy_decoder,
)

run = decode


def test_the_decode_names_everything_it_depends_on() -> None:
    parameters = inspect.signature(ViecapDecoder.decode).parameters
    assert [(name, parameter.kind) for name, parameter in parameters.items() if name != "self"] == [
        ("model", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ] + [
        (name, inspect.Parameter.KEYWORD_ONLY)
        for name in ("image_global", "image_ids", "benchmark", "recipe")
    ]


def test_a_record_has_the_keys_of_the_pcm_decode_and_the_scoring_text() -> None:
    records = run(tiny_model(), max_length=8)
    assert [row["image_id"] for row in records] == [f"img{index}" for index in range(5)]
    for row in records:
        assert set(row) == {"image_id", "caption", "token_ids", "log_probability", "eos_reached"}
        ids = row["token_ids"]
        assert isinstance(ids, list) and 1 <= len(ids) <= 8
        assert row["eos_reached"] == (ids[-1] in STOP_TOKENS) and not set(ids[:-1]) & set(
            STOP_TOKENS
        )
        assert row["caption"] == scoring_text(toy_decode(ids))
        assert row["caption"] == row["caption"].lower() and not row["caption"].endswith(".")
        assert isinstance(row["log_probability"], float) and row["log_probability"] <= 0.0


def test_the_records_end_at_the_length_of_the_best_hypothesis_and_show_an_unfinished_one(
    monkeypatch,
):
    def fake_search(*_, **__):
        return SearchResult(
            torch.tensor([[5, PERIOD, 0, 0], [5, 6, 8, 9]]),
            torch.tensor([2, 4]),
            torch.tensor([True, False]),
            torch.tensor([-1.5, -3.0]),
        )

    monkeypatch.setattr(viecap_decoder, "beam_search", fake_search)
    first, second = run(tiny_model(), 2)
    assert (first["token_ids"], first["caption"], first["eos_reached"]) == (
        [5, PERIOD],
        "w5",
        True,
    )
    assert first["log_probability"] == -1.5
    assert (second["token_ids"], second["caption"], second["eos_reached"]) == (
        [5, 6, 8, 9],
        "w5 w6 w8 w9",
        False,
    )


def test_the_decode_hands_the_search_the_stop_tokens_of_the_tokenizer(monkeypatch) -> None:
    seen = {}

    def fake_search(*_, **settings):
        seen.update(settings)
        return SearchResult(
            torch.tensor([[5]]), torch.tensor([1]), torch.tensor([False]), torch.tensor([-1.0])
        )

    monkeypatch.setattr(viecap_decoder, "beam_search", fake_search)
    run(tiny_model(), 1, beam_size=4, max_length=9)
    assert seen == {"beam_size": 4, "max_new_tokens": 9, "stop_token_ids": STOP_TOKENS}
    assert SPACED_PERIOD in STOP_TOKENS


def test_the_search_of_the_entry_decides_how_the_benchmark_is_decoded() -> None:
    model = tiny_model()
    greedy = RetrievalEntry("coco80", 0.4, "greedy")
    wide = run(model, 8, retrieval=COCO, beam_size=5, max_length=12)
    one = run(model, 8, retrieval=COCO, beam_size=1, max_length=12)
    narrow = run(model, 8, retrieval=greedy, beam_size=5, max_length=12)  # the beam is not read
    assert [row["token_ids"] for row in narrow] == [row["token_ids"] for row in one]
    assert [row["token_ids"] for row in wide] != [row["token_ids"] for row in narrow]


def test_a_batch_decodes_like_its_rows_alone() -> None:
    model = tiny_model()
    together = run(model, 6, batch_size=6, beam_size=3)
    alone = run(model, 6, batch_size=1, beam_size=3)
    for left, right in zip(together, alone, strict=True):
        assert left["token_ids"] == right["token_ids"] and left["caption"] == right["caption"]
        assert left["log_probability"] == pytest.approx(right["log_probability"], abs=1e-4)


def test_decoding_is_deterministic_and_leaves_the_model_as_it_was() -> None:
    model = tiny_model().train()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    first, second = run(model), run(model)
    assert first == second
    assert not model.training  # left in eval mode, like the PCM decode
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())


def test_the_hard_prompt_holds_the_retrieved_entities_best_first(monkeypatch) -> None:
    words = {2: "There", 3: "are", 10: "woman", 11: "room", 12: "cat", 8: ",", 4: "in image."}
    bank = np.zeros((3, 512), dtype=np.float32)
    bank[np.arange(3), np.arange(3)] = 1.0  # woman, room, cat: orthogonal names
    image = np.zeros((1, 512), dtype=np.float16)
    image[0, 0], image[0, 2] = 1.0, 0.995  # a woman and a cat, the woman a little more
    prompts: list[list[int]] = []
    pack = viecap_decoder.pack_prefix
    monkeypatch.setattr(
        viecap_decoder,
        "pack_prefix",
        lambda soft, chosen, embed: (prompts.extend(chosen), pack(soft, chosen, embed))[1],
    )
    pieces = PromptPieces((2, 3), ((10,), (11,), (12,)), (8,), (4,), (9,))
    decoder = ViecapDecoder.build(
        {"vgoi": EntityVocabulary(torch.as_tensor(bank), pieces)},
        toy_decode,
        STOP_TOKENS,
        model=TINY,
        device="cpu",
    )
    run(  # VGOI at the NoCaps threshold 0.2
        tiny_model(),
        1,
        decoder=decoder,
        retrieval=VGOI,
        image_global=type("Rows", (), {"take": lambda _, rows: image[rows]})(),
        image_ids=["x"],
        max_length=2,
    )
    text = " ".join(words[token] for token in prompts[0]).replace(" ,", ",")
    assert text == "There are woman, cat in image."


def test_a_vocabulary_must_be_unit_norm_embeddings_in_a_matrix() -> None:
    with pytest.raises(ValueError, match="unit norm"):
        EntityVocabulary(torch.as_tensor(2.0 * unit_rows(3, seed=1)), TOY_PIECES)
    with pytest.raises(ValueError, match="shape"):
        EntityVocabulary(torch.as_tensor(unit_rows(3, seed=1)[0]), TOY_PIECES)


def test_a_decode_needs_the_vocabulary_of_the_entry() -> None:
    model = tiny_model()
    coco_only = ViecapDecoder.build(
        {"coco80": toy_decoder().vocabularies["coco80"]},
        toy_decode,
        STOP_TOKENS,
        model=TINY,
        device="cpu",
    )
    run(model, 2, decoder=coco_only)  # the COCO entry needs "coco80", which is there
    with pytest.raises(RuntimeError, match="'vgoi'"):  # VGOI is not
        run(model, 2, decoder=coco_only, retrieval=VGOI)


def test_a_decoder_is_built_for_the_vocabulary_and_the_clip_width_of_its_model() -> None:
    banks = toy_decoder().vocabularies
    with pytest.raises(ValueError, match="stop tokens"):
        ViecapDecoder.build(banks, toy_decode, (7, TINY.vocab_size), model=TINY, device="cpu")
    narrow = {"coco80": EntityVocabulary(torch.as_tensor(unit_rows(3, seed=1, dim=64)), TOY_PIECES)}
    with pytest.raises(ValueError, match=r"'coco80'.*64 wide"):
        ViecapDecoder.build(narrow, toy_decode, STOP_TOKENS, model=TINY, device="cpu")
    wide = {"coco80": EntityVocabulary(torch.as_tensor(unit_rows(3, seed=1)).double(), TOY_PIECES)}
    built = ViecapDecoder.build(wide, toy_decode, STOP_TOKENS, model=TINY, device="cpu")
    assert built.vocabularies["coco80"].embeddings.dtype == torch.float32  # as the retrieval needs


def test_the_retrieval_vocabulary_and_threshold_follow_the_entry_of_the_decode(monkeypatch) -> None:
    # Three (four) identical entries: every probability is 1/3 (1/4), so the threshold decides.
    three = np.repeat(unit_rows(1, seed=4), 3, axis=0)
    four = np.repeat(unit_rows(1, seed=4), 4, axis=0)
    marked = {
        "coco80": dataclasses.replace(TOY_PIECES, head=(20,)),
        "vgoi": dataclasses.replace(TOY_PIECES, head=(21,)),
    }
    decoder = toy_decoder({"coco80": three, "vgoi": four})
    decoder = ViecapDecoder.build(
        {
            name: EntityVocabulary(vocabulary.embeddings, marked[name])
            for name, vocabulary in decoder.vocabularies.items()
        },
        toy_decode,
        STOP_TOKENS,
        model=TINY,
        device="cpu",
    )
    model = tiny_model()
    log: list[tuple[int, int]] = []
    build = viecap_decoder.build_prompt_ids
    monkeypatch.setattr(
        viecap_decoder,
        "build_prompt_ids",
        lambda pieces, entities: (
            log.append((pieces.head[0], len(entities))),
            build(pieces, entities),
        )[1],
    )

    def retrieved(entry: RetrievalEntry) -> tuple[int, int]:
        log.clear()
        run(model, 1, decoder=decoder, retrieval=entry, max_length=2)
        return log[0]  # (the vocabulary's head token, entities); equal probabilities: no order

    assert retrieved(RetrievalEntry("coco80", 0.4, "beam")) == (20, 0)  # 0.4 > 1/3
    assert retrieved(RetrievalEntry("vgoi", 0.3, "beam")) == (21, 0)  # 0.3 > 1/4
    assert retrieved(RetrievalEntry("vgoi", 0.2, "beam")) == (21, 3)  # 0.2 < 1/4: the top 3 of four
    # every entry is its own: a lower COCO threshold, another vocabulary for the same benchmark
    assert retrieved(RetrievalEntry("coco80", 0.2, "beam")) == (20, 3)
    # the decoder keeps nothing between two decodes: an earlier entry does not leak into the next
    assert retrieved(COCO) == (20, 0) and retrieved(VGOI) == (21, 3)
