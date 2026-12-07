"""The helpers that compare a data dictionary with a directory (``fakes.dictionaries``) read the
placeholder syntax and find a missing or an unlisted file. The dictionary of each stage is checked
against the files of the stage in ``test_training_dictionary``, ``test_evaluation_dictionary`` and
``test_audit_dictionary``.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from caption_curation.stages.dictionaries import (
    AUDIT_DICTIONARY,
    EVALUATION_ARM_DICTIONARY,
    PCMNET_TRAINING_DICTIONARY,
)
from fakes.dictionaries import (
    check_fields,
    check_files,
    described,
    file_pattern,
    name_pattern,
)

OFFICIAL = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")

# --------------------------------------------------------------------------------------------------
# Comparing a dictionary with a directory
# --------------------------------------------------------------------------------------------------


def test_every_dictionary_has_a_scope_and_describes_its_files():
    for dictionary in (
        PCMNET_TRAINING_DICTIONARY,
        EVALUATION_ARM_DICTIONARY,
        AUDIT_DICTIONARY,
    ):
        assert dictionary["scope"] and dictionary["files"]
        assert all(isinstance(text, str) and text for text in dictionary["files"].values())
        for key, section in dictionary.items():
            if isinstance(section, Mapping) and key != "files":
                assert all(isinstance(text, str | Mapping) and text for text in section.values()), (
                    key
                )


def test_the_speed_of_the_renders_is_described_over_the_whole_call_with_the_model_load():
    from caption_curation.render.ensure import EnsureReport
    from caption_curation.stages.dictionaries import PAIRING_DICTIONARY, SELECTION_DICTIONARY

    pilot = SELECTION_DICTIONARY["pilot/renders.json"]
    texts = (
        PAIRING_DICTIONARY["renders.json"]["ensure"],
        pilot["failed, chunks, seconds"],
        pilot["device, images_per_second"],
        EnsureReport.__doc__,
    )
    assert all("model load" in text for text in texts)


def test_a_listed_file_that_is_missing_and_a_file_that_is_not_listed_both_fail(tmp_path):
    dictionary = {"files": {"a.json": "x", "sub/<name>.csv": "y"}}
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "sub" / "one.csv").write_text("h\n")
    assert check_files(tmp_path, dictionary)["sub/<name>.csv"] == ["sub/one.csv"]
    (tmp_path / "extra.txt").write_text("")
    with pytest.raises(AssertionError, match="written but not listed"):
        check_files(tmp_path, dictionary)
    assert check_files(tmp_path, dictionary, ignore={"extra.txt"})
    (tmp_path / "a.json").unlink()
    with pytest.raises(AssertionError, match=r"a\.json is listed"):
        check_files(tmp_path, dictionary, ignore={"extra.txt"})


def test_the_pattern_helpers_read_the_placeholder_syntax():
    regex = file_pattern("seed_<seed>/windows/window_<NN>/summary.json")
    assert regex.match("seed_1234/windows/window_07/summary.json")
    assert not regex.match("seed_1234/windows/summary.json")
    assert file_pattern("images/").match("images/00001.jpg")
    assert name_pattern("per_image_<metric>").fullmatch("per_image_CIDEr")
    assert described({"a, b": "x", "c": "y"}) == ["a", "b", "c"]
    with pytest.raises(AssertionError, match="fields without an entry"):
        check_fields({"a", "z"}, {"a, b": "x"}, "demo")
    with pytest.raises(AssertionError, match="entries without a field"):
        check_fields({"a"}, {"a, b": "x"}, "demo", exhaustive=True)
