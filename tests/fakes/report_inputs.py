"""The inputs folder of a report for the tests: the published and the earlier numbers every macro
reads, made from the macros themselves (one row per cell a macro points at), a record the history
rows cite and a valid examples file."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from caption_curation.report.inputs import HISTORY_COLUMNS, LITERATURE_COLUMNS
from caption_curation.report.numbers import Cell, Macro
from fakes.report_literature import table_rows
from fakes.report_pictures import examples_document


def literature_rows(macros: tuple[Macro, ...] | list[Macro]) -> list[dict]:
    """The published numbers of the tables (``report_literature.table_rows``) and, for a cell a
    macro reads that they lack, a row of its own."""
    rows = {
        (row["table"], row["label"], row["captioner"], row["setting"], row["metric"]): row
        for row in table_rows()
    }
    orders = {(row["table"], row["label"], row["captioner"]): row["order"] for row in rows.values()}
    for macro in macros:
        for ref in macro.refs:
            if isinstance(ref, Cell) and ref.table == "literature":
                where = dict(ref.where)
                captioner = where.get("captioner") or ""
                key = (where["table"], where["label"], captioner, where["setting"], where["metric"])
                if key in rows:
                    continue
                order = orders.setdefault(key[:3], 100 + len(orders))
                rows[key] = {
                    **dict.fromkeys(LITERATURE_COLUMNS, ""),
                    "table": where["table"],
                    "group": "all",
                    "order": order,
                    "label": where["label"],
                    "indent": 0,
                    "cite": "key",
                    "venue": "V'25",
                    "retrieval": 0,
                    "captioner": captioner,
                    "setting": where["setting"],
                    "metric": where["metric"],
                    "value": 100.0 + len(rows) / 10,
                    "source_table": "Table 1",
                    "source_page": 5,
                }
    return list(rows.values())


def history_keys(macros: tuple[Macro, ...] | list[Macro]) -> list[str]:
    return sorted(
        {
            dict(ref.where)["key"]
            for macro in macros
            for ref in macro.refs
            if isinstance(ref, Cell) and ref.table == "history"
        }
    )


def to_csv(columns: tuple[str, ...], rows: list[dict]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


EXAMPLES = examples_document()


def write_inputs(root: Path, directory: Path, macros, examples: dict | None = None) -> Path:
    """Write ``literature.csv``, ``history.csv`` and ``examples.json`` into ``directory``; the
    history rows cite a record under ``root`` whose SHA-256 they carry."""
    directory.mkdir(parents=True, exist_ok=True)
    record = root / "records" / "earlier.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text('{"note": "an earlier revision measured these"}', encoding="utf-8")
    digest = hashlib.sha256(record.read_bytes()).hexdigest()
    history = [
        {
            "key": key,
            "value": 1.5,
            "unit": "x",
            "source_record": "records/earlier.json",
            "source_sha256": digest,
            "note": "",
        }
        for key in history_keys(macros)
    ]
    (directory / "literature.csv").write_text(
        to_csv(LITERATURE_COLUMNS, literature_rows(macros)), encoding="utf-8"
    )
    (directory / "history.csv").write_text(to_csv(HISTORY_COLUMNS, history), encoding="utf-8")
    (directory / "examples.json").write_text(json.dumps(examples or EXAMPLES), encoding="utf-8")
    return directory
