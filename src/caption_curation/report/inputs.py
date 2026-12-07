"""The inputs folder of a report: the published numbers of other methods, the numbers measured in
an earlier revision and the picks of the example figures.

``literature.csv`` has one row per published number (a method, a setting, a metric), checked
against the papers when it was made; ``history.csv`` has one row per number an earlier revision
measured and r22 does not redo, each with the record it came from and that record's SHA-256, which
is checked here; ``examples.json`` names the examples of the qualitative figures as a registered
rule or as ids with a reason (``examples`` draws them and ``examples_rules`` checks the figures).
The files are validated when they are read, and an invalid file is a ``BadInputError``.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .errors import BadInputError
from .outputs import Row
from .read import Records, number

LITERATURE = "literature.csv"
HISTORY = "history.csv"
EXAMPLES = "examples.json"
LITERATURE_COLUMNS = (
    "table",
    "group",
    "order",
    "label",
    "indent",
    "cite",
    "venue",
    "retrieval",
    "captioner",
    "setting",
    "metric",
    "value",
    "source_table",
    "source_page",
    "note",
)
LITERATURE_TABLES = ("indomain", "crossdomain", "sources", "viecap", "text")
LITERATURE_METRICS = ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE")
HISTORY_COLUMNS = ("key", "value", "unit", "source_record", "source_sha256", "note")
EXAMPLES_SCHEMA = "examples-v1"
_KEY = re.compile(r"[A-Za-z]+")  # a history key is also a macro name: letters only


def _rows(path: Path, columns: tuple[str, ...]) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise BadInputError(
                path,
                f"the columns are {reader.fieldnames}, not {list(columns)}",
                repair="Write the file with exactly these columns in this order",
            )
        return [{key: number(value) for key, value in row.items()} for row in reader]


def _check(path: Path, condition: bool, problem: str, *, repair: str) -> None:
    if not condition:
        raise BadInputError(path, problem, repair=repair)


def literature(records: Records) -> list[Row]:
    """The published numbers, validated: known tables and metrics, a numeric value and a source
    (table and page) for every row, and no number twice."""
    path = records.input_file(LITERATURE, what="published numbers of other methods")
    rows = _rows(path, LITERATURE_COLUMNS)
    seen: set[tuple] = set()
    for position, row in enumerate(rows, start=2):
        where = f"row {position}"
        _check(
            path,
            row["table"] in LITERATURE_TABLES,
            f"{where}: unknown table",
            repair=f"Use one of {LITERATURE_TABLES}",
        )
        _check(
            path,
            isinstance(row["value"], (int, float)),
            f"{where}: value is not a number",
            repair="Write the published number",
        )
        _check(
            path,
            row["metric"] in LITERATURE_METRICS or row["table"] == "text",
            f"{where}: unknown metric {row['metric']!r}",
            repair=f"Use {LITERATURE_METRICS}",
        )
        sourced = bool(row["cite"]) and bool(row["source_table"]) and row["source_page"] is not None
        _check(
            path,
            sourced,
            f"{where}: a row needs a cite key, the table and the page it was taken from",
            repair="Fill cite, source_table and source_page from the paper",
        )
        key = (row["table"], row["label"], row["captioner"], row["setting"], row["metric"])
        _check(path, key not in seen, f"{where}: {key} is listed twice", repair="Keep one row")
        seen.add(key)
    return rows


def history(records: Records) -> list[Row]:
    """The numbers of an earlier revision, validated: a macro-safe key (once), a number and the
    record it came from, which exists and has the SHA-256 the row names."""
    path = records.input_file(HISTORY, what="numbers measured in an earlier revision")
    rows = _rows(path, HISTORY_COLUMNS) if path.stat().st_size else []
    seen: set[str] = set()
    for position, row in enumerate(rows, start=2):
        where = f"row {position}"
        _check(
            path,
            bool(_KEY.fullmatch(str(row["key"]))) and row["key"] not in seen,
            f"{where}: the key {row['key']!r} is not letters only, or is listed twice",
            repair="Use a unique key of letters (it is the macro's name)",
        )
        seen.add(row["key"])
        _check(
            path,
            isinstance(row["value"], (int, float)),
            f"{where}: value is not a number",
            repair="Write the number the record holds",
        )
        record = records.study.root / str(row["source_record"])
        _check(
            path,
            record.is_file(),
            f"{where}: the record {record} does not exist",
            repair="Cite a record that is kept (protocols, runs)",
        )
        digest = records.register(record)
        _check(
            path,
            digest == row["source_sha256"],
            f"{where}: {row['source_record']} has the SHA-256 {digest}, the row says "
            f"{row['source_sha256']}",
            repair="The record changed: check the number and update the row's source_sha256",
        )
    return rows


def examples(records: Records) -> dict[str, Any]:
    """The picks of the example figures, validated (``examples`` draws them): every figure has a
    reason and exactly one of a registered rule (seed, count, filters) or ids, each with a
    reason."""
    path = records.input_file(EXAMPLES, what="the examples of the qualitative figures")
    document = json.loads(path.read_text(encoding="utf-8"))
    repair = f"Follow the schema {EXAMPLES_SCHEMA} (report/inputs.py)"
    _check(
        path,
        document.get("schema") == EXAMPLES_SCHEMA,
        f"the schema is not {EXAMPLES_SCHEMA!r}",
        repair=repair,
    )
    figures = document.get("figures")
    _check(path, isinstance(figures, dict) and bool(figures), "no figures", repair=repair)
    for name, figure in figures.items():
        _check(path, bool(figure.get("reason")), f"{name}: a figure needs a reason", repair=repair)
        has_rule, has_ids = "rule" in figure, "ids" in figure
        _check(
            path,
            has_rule != has_ids,
            f"{name}: give a rule or ids, not both or neither",
            repair=repair,
        )
        if has_rule:
            rule = figure["rule"]
            _check(
                path,
                isinstance(rule.get("seed"), int)
                and isinstance(rule.get("count"), int)
                and rule["count"] >= 1
                and isinstance(rule.get("filters"), dict),
                f"{name}: a rule has an integer seed, a count of at least 1 and filters",
                repair=repair,
            )
        else:
            ids = figure["ids"]
            _check(
                path,
                isinstance(ids, list)
                and bool(ids)
                and all(
                    len({"caption_row", "image_id"} & set(item)) == 1 and bool(item.get("reason"))
                    for item in ids
                ),
                f"{name}: every id has a caption_row or an image_id and a reason",
                repair=repair,
            )
    return document
