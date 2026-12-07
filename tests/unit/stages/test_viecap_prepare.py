"""The one-time preparation of a ViECap fit: the arrays and the entity banks are made once, found
again by their identity, and the decoder gets the banks of the retrieval entries."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from caption_curation.config.viecap import RetrievalEntry
from caption_curation.context import RunContext
from caption_curation.data.viecap_text import PromptPieces, build_prompt_ids
from caption_curation.data.viecap_vocabulary import PROMPT_TEMPLATES, load_vocabulary
from caption_curation.retrieval.entity_bank import build_entity_bank
from caption_curation.stages import viecap_prepare as prepare_module
from caption_curation.stages.viecap_prepare import (
    needed_vocabularies,
    prepare,
    retrieval_banks,
)
from fakes import viecap_stage
from fakes.vectors import unit_rows
from fakes.viecap_stage import COCO80, TEXTS, VGOI


def test_the_profile_needs_the_vocabularies_of_its_three_benchmarks_once(
    tiny: viecap_stage.Tiny,
) -> None:
    assert needed_vocabularies(tiny.config.viecap) == ("coco80", "vgoi")
    only_vgoi = dataclasses.replace(
        tiny.config.viecap, retrieval={"coco": RetrievalEntry("vgoi", 0.4, "beam")}
    )
    assert needed_vocabularies(only_vgoi) == ("vgoi",)


def test_the_preparation_makes_the_arrays_and_the_banks_and_finds_them_again(
    tiny: viecap_stage.Tiny,
) -> None:
    ctx = tiny.context()
    first = prepare(ctx)
    assert len(first.arrays) == len(TEXTS)
    assert set(first.banks) == {"coco80", "vgoi"}
    assert not any(bank.cached for bank in first.banks.values())
    assert first.arrays.directory.parent == ctx.path(prepare_module.VIECAP_CACHE)
    assert tiny.opened == [1]  # one text encoder served both banks
    made = tiny.encoder.calls
    assert made == (len(COCO80) + len(VGOI)) * len(PROMPT_TEMPLATES)

    second = prepare(tiny.context())
    assert second.arrays.identity == first.arrays.identity
    assert all(bank.cached for bank in second.banks.values())
    assert tiny.opened == [1] and tiny.encoder.calls == made  # nothing was encoded again
    for name, bank in second.banks.items():
        assert bank.key == first.banks[name].key
        np.testing.assert_array_equal(bank.embeddings, first.banks[name].embeddings)


def test_a_bank_is_the_prompt_ensemble_of_the_class_names(tiny: viecap_stage.Tiny) -> None:
    ctx = tiny.context()
    bank = retrieval_banks(ctx, ["coco80"])["coco80"]
    expected = build_entity_bank(
        viecap_stage.ToyTextEncoder(),
        load_vocabulary("coco80", ctx.path(ctx.config.viecap.vocabulary_directory)),
        PROMPT_TEMPLATES,
    )
    np.testing.assert_allclose(bank.embeddings, expected, atol=1e-6)
    assert bank.embeddings.shape == (len(COCO80), 512)
    np.testing.assert_allclose(np.linalg.norm(bank.embeddings, axis=1), 1.0, atol=1e-5)
    assert bank.names == tuple(COCO80)


def test_the_bank_key_follows_the_vocabulary_file_the_templates_and_the_encoder(
    tiny: viecap_stage.Tiny, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = tiny.context()
    base = retrieval_banks(ctx, ["coco80"])["coco80"].key

    models = dataclasses.replace(tiny.config.models, clip_revision="another")
    revised = dataclasses.replace(tiny.config, models=models)
    revised_ctx = RunContext(tiny.root, revised, "training", "sync")
    assert retrieval_banks(revised_ctx, ["coco80"])["coco80"].key != base

    (tiny.root / "data/raw/viecap_vocabulary/vieacp_release_coco_categories.json").write_text(
        '["dog", "cat", "bird"]', encoding="utf-8"
    )
    assert retrieval_banks(ctx, ["coco80"])["coco80"].key != base

    # the templates are part of what a bank is: another set is another bank
    (tiny.root / "data/raw/viecap_vocabulary/vieacp_release_coco_categories.json").write_text(
        '["dog", "cat", "ball"]', encoding="utf-8"
    )
    assert retrieval_banks(ctx, ["coco80"])["coco80"].key == base
    monkeypatch.setattr(prepare_module, "PROMPT_TEMPLATES", PROMPT_TEMPLATES[:-1])
    assert retrieval_banks(ctx, ["coco80"])["coco80"].key != base


def test_a_bank_that_does_not_match_its_vocabulary_stops_with_a_repair_hint(
    tiny: viecap_stage.Tiny,
) -> None:
    from caption_curation.utils.integrity import IntegrityError

    ctx = tiny.context()
    bank = retrieval_banks(ctx, ["coco80"])["coco80"]
    np.save(bank.directory / "bank.npy", unit_rows(len(COCO80) + 1, seed=1))
    with pytest.raises(IntegrityError, match="does not match the vocabulary"):
        retrieval_banks(ctx, ["coco80"])


def test_the_record_names_the_arrays_the_banks_and_the_snapshot(tiny: viecap_stage.Tiny) -> None:
    record = prepare(tiny.context()).record()
    assert record["arrays"]["identity"] and record["arrays"]["num_captions"] == len(TEXTS)
    assert "top_entities" not in record["arrays"]  # long lists stay in the cache record
    assert set(record["banks"]) == {"coco80", "vgoi"}
    assert record["banks"]["vgoi"]["classes"] == len(VGOI)
    assert record["tokenizer"] == "toy-tokenizer"
    assert record["gpt2_snapshot"].endswith(tiny.config.viecap.gpt2_revision)


def test_the_decoder_holds_the_banks_of_the_profiles_retrieval_entries(
    tiny: viecap_stage.Tiny,
) -> None:
    decoder = prepare(tiny.context()).decoder(tiny.config.viecap.model, "cpu")
    assert sorted(decoder.vocabularies) == ["coco80", "vgoi"]
    assert decoder.vocabularies["coco80"].embeddings.shape == (len(COCO80), 512)
    assert decoder.vocabularies["vgoi"].embeddings.shape == (len(VGOI), 512)
    # the pieces of a vocabulary write the template of training: "There are", the entities of the
    # retrieved indices, " in image."
    pieces = decoder.vocabularies["coco80"].pieces
    expected = PromptPieces.build(viecap_stage.toy_tokenizer(), COCO80)
    assert pieces == expected
    assert len(build_prompt_ids(pieces, [0, 2])) > len(build_prompt_ids(pieces, [0]))
    assert decoder.decode_text([3, 4]) == viecap_stage.toy_tokenizer().decode([3, 4])
    assert decoder.stop_token_ids == viecap_stage.toy_tokenizer().stop_ids


def test_a_missing_gpt2_snapshot_names_the_download_tool(
    tiny: viecap_stage.Tiny, tmp_path: Path
) -> None:
    import shutil

    shutil.rmtree(tiny.root / "models")
    with pytest.raises(FileNotFoundError, match="prepare_resources"):
        prepare(tiny.context())
