"""The entity vocabularies and the prompt templates of the ViECap captioner."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from caption_curation.data.viecap_vocabulary import (
    PLACEHOLDER,
    PROMPT_TEMPLATES,
    VOCABULARY_FILES,
    load_vocabulary,
)
from caption_curation.utils.integrity import IntegrityError
from fakes.paths import REPOSITORY

REAL = REPOSITORY / "data" / "raw" / "viecap_vocabulary"


def write_files(directory: Path) -> None:
    (directory / VOCABULARY_FILES["vgoi"]).write_text(
        json.dumps({"cat": 3, "air conditioner": 1, "dog": 2}), encoding="utf-8"
    )
    (directory / VOCABULARY_FILES["coco80"]).write_text(
        json.dumps(["person", "Hair  Drier"]), encoding="utf-8"
    )
    (directory / VOCABULARY_FILES["vg_objects"]).write_text(
        json.dumps(["bus", "dog"]), encoding="utf-8"
    )
    with (directory / VOCABULARY_FILES["openimages"]).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([["LabelName", "DisplayName"], ["/m/1", "Adhesive tape"], ["/m/2", "Cat"]])


def test_vocabularies_are_lower_case_tuples_in_index_order(tmp_path: Path) -> None:
    write_files(tmp_path)
    assert load_vocabulary("vgoi", tmp_path) == ("air conditioner", "dog", "cat")
    assert load_vocabulary("coco80", tmp_path) == ("person", "hair drier")
    assert load_vocabulary("openimages", tmp_path) == ("adhesive tape", "cat")
    assert load_vocabulary("vg_objects", tmp_path) == ("bus", "dog")


def test_a_bad_vocabulary_is_refused(tmp_path: Path) -> None:
    write_files(tmp_path)
    (tmp_path / VOCABULARY_FILES["vgoi"]).write_text(json.dumps({"a": 1, "b": 3}), encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_vocabulary("vgoi", tmp_path)  # indices are not 1..N
    (tmp_path / VOCABULARY_FILES["coco80"]).write_text(json.dumps(["Cat", "cat"]), encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_vocabulary("coco80", tmp_path)  # a duplicate after the cleaning
    with pytest.raises(IntegrityError):
        load_vocabulary("visual-genome", tmp_path)


RELEASE_ENSEMBLE = (
    REPOSITORY / "data/raw/upstream/viecap/src/generating_prompt_ensemble.py"
)  # the release's code, read-only


def test_the_templates_are_the_seven_of_the_release() -> None:
    assert PROMPT_TEMPLATES == (
        "itap of a {}.",
        "a bad photo of the {}.",
        "a origami {}.",
        "a photo of the large {}.",
        "a {} in a video game.",
        "art of the {}.",
        "a photo of the small {}.",
    )
    assert all(template.count(PLACEHOLDER) == 1 for template in PROMPT_TEMPLATES)


@pytest.mark.skipif(
    not RELEASE_ENSEMBLE.is_file(), reason="the ViECap release is not on this machine"
)
def test_the_templates_equal_the_list_in_the_release_code() -> None:
    import ast
    import re

    text = RELEASE_ENSEMBLE.read_text(encoding="utf-8")
    block = re.search(r"prompt_templates = (\[.*?\])", text, flags=re.DOTALL)
    assert block is not None
    assert tuple(ast.literal_eval(block.group(1))) == PROMPT_TEMPLATES


@pytest.mark.skipif(not REAL.is_dir(), reason="the ViECap vocabulary files are not on this machine")
def test_released_files_match_their_recorded_sha256() -> None:
    members = json.loads((REAL / "SOURCES.json").read_text(encoding="utf-8"))["members"]
    for name in VOCABULARY_FILES.values():
        assert hashlib.sha256((REAL / name).read_bytes()).hexdigest() == members[name]["sha256"]
    sizes = {key: len(load_vocabulary(key, REAL)) for key in VOCABULARY_FILES}
    assert sizes == {"vgoi": 1848, "coco80": 80, "openimages": 601, "vg_objects": 17069}
