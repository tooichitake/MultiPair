"""The inputs folder: the published numbers, the earlier numbers with the records they cite, and
the picks of the example figures."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from caption_curation.report import inputs as report_inputs
from caption_curation.report.errors import BadInputError
from caption_curation.report.read import Records
from fakes.report_inputs import EXAMPLES, history_keys, literature_rows, to_csv

LITERATURE = [
    {
        "table": "indomain",
        "group": "g",
        "order": 1,
        "label": "SynC",
        "indent": 1,
        "cite": "sync",
        "venue": "MM'25",
        "retrieval": 0,
        "captioner": "PCM-Net",
        "setting": "coco",
        "metric": "CIDEr",
        "value": 112.0,
        "source_table": "Table 1",
        "source_page": 7,
        "note": "",
    },
]


def records_with(tmp_path: Path, study, name: str, text: str) -> Records:
    (tmp_path / name).write_text(text, encoding="utf-8")
    return Records(study, tmp_path)


def test_the_published_numbers_are_read_with_their_source(fresh, tmp_path: Path) -> None:
    _, study, _ = fresh()
    text = to_csv(report_inputs.LITERATURE_COLUMNS, LITERATURE)
    rows = report_inputs.literature(records_with(tmp_path, study, "literature.csv", text))
    assert rows[0]["value"] == 112.0 and rows[0]["source_page"] == 7 and rows[0]["retrieval"] == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"table": "nowhere"}, "unknown table"),
        ({"value": "n/a"}, "not a number"),
        ({"metric": "BLEU"}, "unknown metric"),
        ({"source_page": ""}, "cite key, the table and the page"),
        ({"cite": ""}, "cite key, the table and the page"),
    ],
)
def test_a_published_number_without_a_source_or_in_an_unknown_place_is_refused(
    fresh, tmp_path: Path, change: dict, message: str
) -> None:
    _, study, _ = fresh()
    text = to_csv(report_inputs.LITERATURE_COLUMNS, [LITERATURE[0] | change])
    with pytest.raises(BadInputError, match=message):
        report_inputs.literature(records_with(tmp_path, study, "literature.csv", text))


def test_a_published_number_listed_twice_and_a_wrong_header_are_refused(fresh, tmp_path) -> None:
    _, study, _ = fresh()
    text = to_csv(report_inputs.LITERATURE_COLUMNS, LITERATURE * 2)
    with pytest.raises(BadInputError, match="listed twice"):
        report_inputs.literature(records_with(tmp_path, study, "literature.csv", text))
    with pytest.raises(BadInputError, match="columns"):
        report_inputs.literature(records_with(tmp_path, study, "literature.csv", "a,b\n1,2\n"))


def test_a_history_row_cites_a_record_that_has_the_hash_it_names(fresh, inputs: Path) -> None:
    root, study, _ = fresh()
    from caption_curation.report.macros import MACROS
    from fakes.report_inputs import write_inputs

    folder = write_inputs(root, root / "in2", MACROS)
    records = Records(study, folder)
    rows = report_inputs.history(records)
    assert [row["key"] for row in rows] == history_keys(MACROS)
    assert records.reads[(root / "records/earlier.json").relative_to(root).as_posix()]
    (root / "records/earlier.json").write_text("changed")
    with pytest.raises(BadInputError, match="changed"):
        report_inputs.history(Records(study, folder))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"key": "two words"}, "letters only"),
        ({"value": "x"}, "not a number"),
        ({"source_record": "records/gone.json"}, "does not exist"),
        ({"source_sha256": "0" * 64}, "SHA-256"),
    ],
)
def test_a_history_row_with_a_bad_key_number_or_record_is_refused(
    fresh, tmp_path: Path, change: dict, message: str
) -> None:
    root, study, _ = fresh()
    from caption_curation.report.macros import MACROS
    from fakes.report_inputs import write_inputs

    folder = write_inputs(root, tmp_path / "in", MACROS)
    rows = list(__import__("csv").DictReader((folder / "history.csv").open()))
    rows[0] |= change
    (folder / "history.csv").write_text(to_csv(report_inputs.HISTORY_COLUMNS, rows))
    with pytest.raises(BadInputError, match=message):
        report_inputs.history(Records(study, folder))


def test_the_picks_of_the_figures_are_a_registered_rule_or_ids_with_a_reason(
    fresh, tmp_path: Path
) -> None:
    _, study, _ = fresh()
    text = json.dumps(EXAMPLES)
    document = report_inputs.examples(records_with(tmp_path, study, "examples.json", text))
    assert set(document["figures"]) == {
        "teaser",
        "qualitative_captions",
        "qualitative_selected",
        "qualitative_training_pairs",
        "qualitative_training_pairs_sources",
        "qualitative_rerendered",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "v0"},
        {"figures": {}},
        {"figures": {"a": {"reason": "", "rule": {"seed": 1, "count": 1, "filters": {}}}}},
        {"figures": {"a": {"reason": "r"}}},
        {
            "figures": {
                "a": {
                    "reason": "r",
                    "rule": {"seed": 1, "count": 1, "filters": {}},
                    "ids": [{"image_id": 1, "reason": "x"}],
                }
            }
        },
        {"figures": {"a": {"reason": "r", "rule": {"seed": "1", "count": 1, "filters": {}}}}},
        {"figures": {"a": {"reason": "r", "rule": {"seed": 1, "count": 0, "filters": {}}}}},
        {"figures": {"a": {"reason": "r", "ids": [{"caption_row": 1}]}}},
        {
            "figures": {
                "a": {"reason": "r", "ids": [{"caption_row": 1, "image_id": 2, "reason": "x"}]}
            }
        },
    ],
)
def test_an_example_file_that_is_not_the_schema_is_refused(fresh, tmp_path, change: dict) -> None:
    _, study, _ = fresh()
    text = json.dumps(EXAMPLES | change)
    with pytest.raises(BadInputError):
        report_inputs.examples(records_with(tmp_path, study, "examples.json", text))


def test_the_literature_of_the_macros_is_made_from_their_cells() -> None:
    from caption_curation.report.macros import MACROS

    rows = literature_rows(MACROS)
    assert {row["table"] for row in rows} <= set(report_inputs.LITERATURE_TABLES) and rows


def test_the_published_and_the_earlier_numbers_are_opened_by_the_inputs_output_only() -> None:
    """One copy of the inputs: the tables of the paper and the macros read ``ctx.tables``."""
    package = Path(report_inputs.__file__).parent
    reader = re.compile(r"\b(literature|history)\(ctx\.records\b")
    readers = sorted(path.name for path in package.glob("*.py") if reader.search(path.read_text()))
    assert readers == ["manifest.py"]
