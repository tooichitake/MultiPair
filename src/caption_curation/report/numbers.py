"""The numbers of the running text: macros with a printed value and the source of every one.

A macro (``Macro``) names where its value comes from: a cell of a table the report built (kind
``record``: the table passes a field of a native record through), of the literature or history
input (``input``, ``history``), or a registered function of such cells (``derived``: a sum, a
difference, a share). ``build_numbers`` resolves every macro against the tables, writes
``numbers.csv`` (value, printed form, source file and field, SHA-256 of the input), ``macros.tex``
(one ``\\newcommand`` per macro) and checks that the two list the same macros. A macro that cannot
be resolved is an error in a formal report and is left out, with the reason, in a smoke report.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import MacroError
from .outputs import Row

KINDS = ("record", "input", "history", "derived")
INPUT_TABLES = {"literature": "literature.csv", "history": "history.csv"}
_NAME = re.compile(r"[A-Za-z]+")
_NEWCOMMAND = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")
MINUS = r"\ensuremath{-}"


THIN_SPACE = r"\,"  # the separator of digit groups
GROUPED_DIGITS = 5  # the fewest integer digits that are grouped (IEEE: 62\,000, but 4000)


def grouped(text: str) -> str:
    """A plain decimal number with the digits of its integer part grouped by threes with thin
    spaces when it has at least ``GROUPED_DIGITS`` of them (IEEE Editorial Style Manual)."""
    whole, dot, fraction = text.partition(".")
    if len(whole) < GROUPED_DIGITS:
        return text
    head = len(whole) % 3 or 3
    groups = [whole[:head]] + [whole[i : i + 3] for i in range(head, len(whole), 3)]
    return THIN_SPACE.join(groups) + dot + fraction


@dataclass(frozen=True)
class Format:
    """How a value is printed: ``scale`` multiplies it (CIDEr x100), ``decimals`` rounds it,
    ``sign`` puts an explicit plus on a positive value, ``percent`` multiplies a share by 100 and
    adds ``\\%``, ``thousands`` groups the digits of a number of five or more integer digits by
    thin spaces (IEEE style: ``542\\,401``, but ``5000``) and ``suffix`` is appended as it is."""

    decimals: int = 2
    scale: float = 1.0
    sign: bool = False
    percent: bool = False
    thousands: bool = False
    suffix: str = ""

    def rounded(self, value: float) -> float:
        """The value as this format prints it (native units): what a reader of the printed number
        has in hand."""
        factor = 100.0 if self.percent else self.scale
        return float(f"{value * factor:.{self.decimals}f}") / factor

    def printed(self, value: float | str) -> str:
        if isinstance(value, str):
            return value
        value = value * (100.0 if self.percent else self.scale)
        plain = f"{abs(value):.{self.decimals}f}"
        text = grouped(plain) if self.thousands else plain
        if float(plain) != 0.0:
            text = (MINUS if value < 0 else ("+" if self.sign else "")) + text
        return text + (r"\%" if self.percent else "") + self.suffix


@dataclass(frozen=True)
class Cell:
    """One value of a table: the column of the single row whose columns equal ``where``."""

    table: str
    column: str
    where: tuple[tuple[str, Any], ...] = ()

    def describe(self) -> str:
        return f"{self.column} [{', '.join(f'{key}={value}' for key, value in self.where)}]"


@dataclass(frozen=True)
class Rows:
    """The rows of a table whose columns equal ``where`` (an operand of a derivation over rows):
    the rows themselves, or with ``column`` the list of that column's values."""

    table: str
    where: tuple[tuple[str, Any], ...] = ()
    column: str | None = None

    def describe(self) -> str:
        found = f"{self.column} of " if self.column else ""
        return f"{found}rows [{', '.join(f'{key}={value}' for key, value in self.where)}]"


@dataclass(frozen=True)
class Use:
    """The value of another macro (declared before it): an operand that is itself derived."""

    macro: str
    table: str = "macros"

    def describe(self) -> str:
        return f"macro {self.macro}"


Ref = Cell | Rows | Use


@dataclass(frozen=True)
class Macro:
    name: str
    kind: str
    refs: tuple[Ref, ...]
    fmt: Format
    derivation: str = "value"


# ---- the registered functions of ``derived`` macros --------------------------------------------


def value(a: float) -> float:
    return a


def difference(a: float, b: float, fmt: Format) -> float:
    """The difference of the two values as ``fmt`` prints them, so that subtracting the printed
    numbers gives the printed difference."""
    return fmt.rounded(a) - fmt.rounded(b)


def total(*values: float) -> float:
    return sum(values)


def share(part: float, whole: float) -> float:
    return part / whole


def ratio(a: float, b: float) -> float:
    return a / b


def complement(a: float) -> float:
    return 1.0 - a


def smallest(*values: float) -> float:
    return min(values)


def largest(*values: float) -> float:
    return max(values)


def count(*values: float) -> int:
    """How many operands there are (the settings behind a range)."""
    return len(values)


def smallest_of(values: list[float]) -> float:
    return min(values)


def largest_of(values: list[float]) -> float:
    return max(values)


def distinct(values: list) -> int:
    """How many different values a column has (the sources of a study, the test sets)."""
    return len(set(values))


def points_over(score: float, published: float, fmt: Format) -> float:
    """A measured score (native scale, CIDEr about 1) minus a published number (as printed in its
    paper, CIDEr about 100), in points, the score as ``fmt`` prints it."""
    return fmt.rounded(100.0 * score) - published


def points_under(published: float, score: float, fmt: Format) -> float:
    """A published number (CIDEr about 100) minus a measured score (native scale), in points, the
    score as ``fmt`` prints it."""
    return published - fmt.rounded(100.0 * score)


def views_per_caption(steps: float, batch: float, captions: float) -> float:
    """How often training sees each retained caption: the optimizer steps times the batch size over
    the retained captions."""
    return steps * batch / captions


def long_sample_share(rows: list[Row]) -> float:
    """The share of the training samples that belong to long captions: a caption with k pictures
    gives k samples, so the long captions of the group with k pictures give k x long_captions."""
    return sum(row["pictures_per_caption"] * row["long_captions"] for row in rows) / sum(
        row["samples"] for row in rows
    )


# Derivations that subtract printed values: they receive the macro's format.
PRINTED_DIFFERENCES = frozenset({"difference", "points_over", "points_under"})

DERIVATIONS: dict[str, Callable[..., float]] = {
    function.__name__: function
    for function in (
        value,
        difference,
        total,
        share,
        ratio,
        complement,
        smallest,
        largest,
        count,
        smallest_of,
        largest_of,
        distinct,
        points_over,
        points_under,
        long_sample_share,
        views_per_caption,
    )
}


# ---- resolving ---------------------------------------------------------------------------------


def _select(rows: Sequence[Row], where: tuple[tuple[str, Any], ...]) -> list[Row]:
    return [row for row in rows if all(row.get(key) == wanted for key, wanted in where)]


def resolve(ref: Ref, tables: dict[str, list[Row]], macro: str, values: dict[str, Any]) -> Any:
    """The value a ref points at; the table must exist, the selection must be one row for a cell
    and the value must not be null."""
    if isinstance(ref, Use):
        if ref.macro not in values:
            raise MacroError(macro, f"the macro {ref.macro} is not declared before it")
        return values[ref.macro]
    if ref.table not in tables:
        raise MacroError(macro, f"the table {ref.table} was not built")
    found = _select(tables[ref.table], ref.where)
    if isinstance(ref, Rows):
        if not found:
            raise MacroError(macro, f"no row of {ref.table} matches {ref.describe()}")
        if ref.column is None:
            return found
        if any(row.get(ref.column) is None for row in found):
            raise MacroError(macro, f"{ref.table} {ref.describe()} has a null")
        return [row[ref.column] for row in found]
    if len(found) != 1:
        raise MacroError(macro, f"{len(found)} rows of {ref.table} match {ref.describe()}")
    if ref.column not in found[0]:
        raise MacroError(macro, f"the table {ref.table} has no column {ref.column}")
    if found[0][ref.column] is None:
        raise MacroError(macro, f"{ref.table} {ref.describe()} is null")
    return found[0][ref.column]


def check_macros(macros: Sequence[Macro]) -> None:
    """Every macro has a legal name used once, a kind, a source and a registered derivation of
    the right number of operands."""
    seen: set[str] = set()
    for macro in macros:
        if not _NAME.fullmatch(macro.name):
            raise MacroError(macro.name, "a macro name is ASCII letters only")
        if macro.name in seen:
            raise MacroError(macro.name, "the name is used twice")
        seen.add(macro.name)
        if macro.kind not in KINDS:
            raise MacroError(macro.name, f"the kind {macro.kind!r} is not one of {KINDS}")
        if not macro.refs:
            raise MacroError(macro.name, "a macro needs a source field")
        if macro.derivation not in DERIVATIONS:
            raise MacroError(macro.name, f"the derivation {macro.derivation!r} is not registered")
        if macro.kind != "derived" and (len(macro.refs) != 1 or macro.derivation != "value"):
            raise MacroError(macro.name, f"a {macro.kind} macro reads one cell, unchanged")


def evaluate(macro: Macro, tables: dict[str, list[Row]], values: dict[str, Any]) -> Any:
    operands = [resolve(ref, tables, macro.name, values) for ref in macro.refs]
    if macro.derivation in PRINTED_DIFFERENCES:
        return DERIVATIONS[macro.derivation](*operands, macro.fmt)
    return DERIVATIONS[macro.derivation](*operands)


def numbers_row(macro: Macro, result: Any, hashes: dict[str, str]) -> Row:
    """The ``numbers.csv`` row of a resolved macro. ``hashes`` holds the SHA-256 of each input file
    by its name and, for every macro already written, the hashes it rests on (a ``Use`` operand
    passes them on, so a macro that derives from a history number names ``history.csv``)."""
    files = [
        "macros.tex" if isinstance(ref, Use) else INPUT_TABLES.get(ref.table, f"{ref.table}.csv")
        for ref in macro.refs
    ]
    resting = [
        hashes.get(ref.macro if isinstance(ref, Use) else INPUT_TABLES.get(ref.table, ""), "")
        for ref in macro.refs
    ]
    return {
        "macro": macro.name,
        "value": result,
        "printed": macro.fmt.printed(result),
        "kind": macro.kind,
        "source_file": " | ".join(dict.fromkeys(files)),
        "source_field": " | ".join(ref.describe() for ref in macro.refs),
        "derivation": macro.derivation,
        "input_sha256": ";".join(
            dict.fromkeys(digest for part in resting for digest in part.split(";") if digest)
        ),
    }


def macros_tex(rows: Sequence[Row]) -> str:
    lines = [
        "% Written by caption_curation.report; do not edit by hand. Needs \\usepackage{xspace}.",
        "% CIDEr values are x100, shares carry their percent sign, a negative number has",
        "% \\ensuremath{-}. Every macro has a row in numbers.csv (value, source file and field).",
    ]
    lines += [f"\\newcommand{{\\{row['macro']}}}{{{row['printed']}\\xspace}}" for row in rows]
    return "\n".join(lines) + "\n"


def check_listing(text: str, rows: Sequence[Row]) -> None:
    """``macros.tex`` defines exactly the macros ``numbers.csv`` lists, each once."""
    defined = _NEWCOMMAND.findall(text)
    listed = [row["macro"] for row in rows]
    if len(defined) != len(set(defined)) or set(defined) != set(listed):
        extra = sorted(set(defined) - set(listed))
        absent = sorted(set(listed) - set(defined))
        raise MacroError(
            ",".join(extra or absent) or "macros.tex",
            f"macros.tex and numbers.csv differ (defined without a row: {extra}, rows without a "
            f"definition: {absent}) or a macro is defined twice",
        )
