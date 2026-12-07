"""The ``numbers`` output: ``numbers.csv`` and ``macros.tex``.

Every macro of ``macros.MACROS`` is resolved against the tables the report built and the two input
tables (``literature``, ``history``), which the ``inputs`` output read. A formal report stops at a
macro it cannot resolve; a smoke report leaves it out and names the reason in ``manifest.json``.
"""

from __future__ import annotations

from .errors import MacroError
from .inputs import HISTORY, LITERATURE
from .macros import MACROS
from .numbers import (
    check_listing,
    check_macros,
    evaluate,
    macros_tex,
    numbers_row,
)
from .outputs import BuildContext, Built, Row


def build_numbers(ctx: BuildContext) -> Built:
    tables = ctx.tables
    hashes = {name: ctx.records.input_hash(name) for name in (LITERATURE, HISTORY)}
    check_macros(MACROS)
    rows: list[Row] = []
    values: dict = {}
    skipped: dict[str, str] = {}
    for macro in MACROS:
        try:
            result = evaluate(macro, tables, values)
        except MacroError as error:
            if not ctx.study.smoke:
                raise
            skipped[macro.name] = str(error).split("\n")[0]
            continue
        values[macro.name] = result
        rows.append(numbers_row(macro, result, hashes))
        hashes[macro.name] = rows[-1]["input_sha256"]
    text = macros_tex(rows)
    check_listing(text, rows)
    return Built(
        tables={"numbers": rows},
        texts={"macros.tex": text},
        skipped=skipped,
    )
