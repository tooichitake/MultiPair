"""The macros that read the inputs folder against the real inputs of the paper.

``tests/fixtures/report_inputs/`` is derived from the paper's inputs folder by
``tools/make_report_inputs_fixture.py`` (the real folder is not in the repository;
the fixture is the same files with one stand-in record for the history rows to cite). Every macro
of kind ``input`` and
``history`` must resolve in it, so a selector in a macro module that no published row matches (the
synthetic inputs of the other tests are made from the macros' own selectors and cannot show it)
fails here.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from caption_curation.report import inputs as report_inputs
from caption_curation.report.errors import MacroError
from caption_curation.report.macros import MACROS
from caption_curation.report.numbers import evaluate
from caption_curation.report.read import Records
from caption_curation.report.study import CaptionerEntry, Profile, Study

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/fixtures/report_inputs"
REAL = Path(os.environ.get("REPORT_INPUTS", ROOT / "report_inputs"))  # the paper's inputs
EXPECTED_PUBLISHED = {  # SynC and PCM-Net as their papers report them (Table 1, Table 2)
    "citedSyncCoco": 112.0,
    "citedSyncFlickr": 65.8,
    "citedSyncCcmCoco": 47.7,
    "citedSyncSsmCoco": 49.1,
}


@pytest.fixture(scope="module")
def tables() -> dict[str, list[dict]]:
    entry = CaptionerEntry("pcmnet", "p.toml", ("sync",), (1,), 1, ("coco",), (), False, ())
    study = Study(ROOT, "fixture", True, (), (Profile("coco", "r", ROOT, (entry,)),))
    records = Records(study, FIXTURE)
    report_inputs.examples(records)
    return {
        "literature": report_inputs.literature(records),
        "history": report_inputs.history(records),
    }


def test_every_input_and_history_macro_resolves_in_the_real_inputs(tables) -> None:
    resolved = unresolved = 0
    for macro in MACROS:
        if macro.kind not in ("input", "history"):
            continue
        try:
            value = evaluate(macro, tables, {})
        except MacroError:
            unresolved += 1
            continue
        assert isinstance(value, (int, float)), macro.name
        resolved += 1
    assert resolved >= 9 and unresolved == 0


def test_the_published_numbers_of_the_text_are_the_values_of_the_papers(tables) -> None:
    values = {
        macro.name: evaluate(macro, tables, {})
        for macro in MACROS
        if macro.name in EXPECTED_PUBLISHED
    }
    assert values == EXPECTED_PUBLISHED


@pytest.mark.skipif(not REAL.is_dir(), reason="the inputs folder is not in the repository")
def test_the_fixture_still_equals_the_real_inputs() -> None:
    for name in ("literature.csv", "examples.json"):
        assert (FIXTURE / name).read_bytes() == (REAL / name).read_bytes(), name

    def rows(path: Path) -> list[tuple]:
        with path.open(newline="", encoding="utf-8") as stream:
            return [
                (row["key"], row["value"], row["unit"], row["note"])
                for row in csv.DictReader(stream)
            ]

    assert rows(FIXTURE / "history.csv") == rows(REAL / "history.csv")
