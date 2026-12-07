"""Helpers of the tests of the tidy tables: build one table and select its rows."""

from __future__ import annotations

from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records


def table(builder, records: Records, name: str) -> list[dict]:
    return builder(BuildContext(records)).tables[name]


def where(rows: list[dict], **keys) -> list[dict]:
    return [row for row in rows if all(row.get(key) == value for key, value in keys.items())]
