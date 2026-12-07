"""The report's data dictionary and README against the manifest, the builders and the code: every
file the manifest lists has an entry and no entry names a missing file; a table or figure names the
tidy tables and columns it reads, and they are the ones its builder reads; the README names every
output, option, error and macro function."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from caption_curation.report import cli, errors, numbers, read
from caption_curation.report.dictionary import REPORT_DICTIONARY
from caption_curation.report.dictionary_outputs import FIGURES, INPUTS, READS
from caption_curation.report.dictionary_tables import TABLES, TEX_TABLES
from caption_curation.report.inputs import HISTORY_COLUMNS, LITERATURE_COLUMNS
from caption_curation.report.manifest import OUTPUTS
from caption_curation.report.outputs import BuildContext
from fakes.dictionaries import check_written_tree, described, file_pattern

README = Path(read.__file__).with_name("README.md")
FILES = {file for output in OUTPUTS for file in output.files}
OUTPUT_FILES = sorted(
    file for file in FILES if file.startswith("tables/") or file.endswith(".pdf")
)  # the picture figures (jpg crops, tex fragments) are described in dictionary_pictures


def columns(text: str) -> set[str]:
    return {name.strip() for name in text.split(",")}


def test_every_file_the_manifest_lists_has_an_entry_and_no_entry_names_a_missing_file(
    built: Path,
) -> None:
    listed = set(REPORT_DICTIONARY["files"])
    assert listed == FILES | {"manifest.json"}
    written = {path.relative_to(built).as_posix() for path in built.rglob("*") if path.is_file()}
    patterns = [file_pattern(name) for name in listed | {"data_dictionary.json"}]
    assert all(any(p.match(name) for p in patterns) for name in written)
    assert {name for name in listed if "<" not in name} <= written | {"data_dictionary.json"}
    check_written_tree(built)  # and the fields of every written CSV are described


def test_every_table_and_figure_has_an_entry_and_a_section_of_its_reads() -> None:
    assert len(OUTPUT_FILES) == 20 + 2
    assert set(OUTPUT_FILES) == {f"tables/{name}.tex" for name in TEX_TABLES} | {
        f"figures/{name}.pdf" for name in FIGURES
    }
    assert set(READS) == set(OUTPUT_FILES)
    for file in OUTPUT_FILES:
        assert REPORT_DICTIONARY[file] == READS[file] and REPORT_DICTIONARY["files"][file]


def test_the_columns_a_section_names_are_columns_of_the_table_it_names() -> None:
    known = {name: described(table["columns"]) for name, table in TABLES.items()}
    known["literature"], known["history"] = (
        columns(", ".join(INPUTS[file])) for file in ("literature.csv", "history.csv")
    )
    for file, section in READS.items():
        for table, used in section.items():
            assert table in known, (file, table)
            assert columns(used) <= set(known[table]), (
                file,
                table,
                columns(used) - set(known[table]),
            )


def test_the_inputs_section_describes_every_column_of_the_input_files() -> None:
    assert columns(", ".join(INPUTS["literature.csv"])) == set(LITERATURE_COLUMNS)
    assert columns(", ".join(INPUTS["history.csv"])) == set(HISTORY_COLUMNS)
    assert REPORT_DICTIONARY["inputs"] == INPUTS


class Recorded(dict):
    """A row that records the fields a builder reads (and refuses to be iterated: a table that
    walks a whole row reads every column, which the dictionary could not name)."""

    def __init__(self, row: dict, reads: set[str]) -> None:
        super().__init__(row)
        self.reads = reads

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)

    def __contains__(self, key) -> bool:
        self.reads.add(key)
        return super().__contains__(key)

    def __iter__(self):
        raise AssertionError("a table or figure walks a whole row of a tidy table")

    keys = values = items = __iter__


@pytest.mark.parametrize("file", OUTPUT_FILES)
def test_a_table_or_figure_reads_exactly_the_columns_its_section_names(
    context: BuildContext, file: str
) -> None:
    output = next(o for o in OUTPUTS if file in o.files)
    logs = {name: set() for name in context.tables}
    wrapped = {
        name: [Recorded(row, logs[name]) for row in rows] for name, rows in context.tables.items()
    }
    output.builder(BuildContext(context.records, wrapped))
    read_columns = {name: sorted(used) for name, used in logs.items() if used}
    assert read_columns == {name: sorted(columns(used)) for name, used in READS[file].items()}


# ---- the README ---------------------------------------------------------------------------------


def test_the_readme_names_every_output_file_option_error_and_macro_function() -> None:
    text = README.read_text(encoding="utf-8")
    for file in FILES - set(OUTPUT_FILES):
        assert f"`{file}`" in text or f"`{Path(file).stem}.csv`" in text, file
    assert "`tables/tab_*.tex`" in text and "`figures/fig_gain.pdf`" in text
    options = {option for action in cli.parser()._actions for option in action.option_strings}
    assert {"--protocol", "--smoke", "--profile", "--inputs", "--out"} <= options
    assert all(option in text for option in options - {"-h", "--help"})
    classes = [
        cls.__name__
        for _, cls in inspect.getmembers(errors, inspect.isclass)
        if issubclass(cls, errors.ReportError)
    ]
    assert all(f"`{name}`" in text for name in classes if name != "ReportError"), classes
    assert all(name in text for name in numbers.DERIVATIONS)
    kinds = ("record", "input", "history", "derived")
    assert all(f"`{kind}`" in text for kind in kinds)
    assert "numbers.csv" in text and "macros.tex" in text and "manifest.json" in text


def test_the_readme_names_the_records_the_report_reads() -> None:
    text = README.read_text(encoding="utf-8")
    files = {Path(kind.template).name for kind in read.KINDS.values()}
    stages = {kind.template.split("/")[0] for kind in read.KINDS.values()}
    assert all(stage in text for stage in stages)
    named = set(re.findall(r"[\w.]+\.(?:json|jsonl|csv|npz)", text))
    for kind in ("summary.json", "readings.csv", "windows.csv", "selection.csv", "judge.json"):
        assert kind in files and kind in named, kind
