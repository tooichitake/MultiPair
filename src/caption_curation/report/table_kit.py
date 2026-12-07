"""The pieces every table of the paper is built from: the points of a reading, the published rows,
the best and second-best marks and the shell of a ``tabular``.

A table module only formats the numbers of the tidy tables it is given (``BuildContext.tables``):
it picks, sorts, joins and prints, and computes nothing. A number of one of our rows that the
tables lack is a ``MissingCellError`` that names the table, the row and the column; a published
number that the literature lacks prints as ``--``, which is what the paper writes for a number that
is not reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..benchmarks import benchmark_spec
from ..registry import method_title
from .errors import MissingCellError, ReportError
from .latex import MISSING, RETRIEVAL, bold, cite, escape, underline
from .numbers import Format
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN, MAIN_CAPTIONER, SOURCE_TITLES

# The quantity a results table reads from ``results_long`` (native scale) is printed in points,
# the native score x 100 (the scale of the published numbers).
POINTS = 100.0
# A setting as a table prints it: the source the model is trained on and the test set it is read on.
ARROW = r"{} $\Rightarrow$ {}"
# The decimals of a seed's CIDEr and of the mean in the per-seed tables: with two decimals for a
# seed, the mean of the printed seeds rounds to the printed mean (one decimal, as every table).
SEED_DECIMALS, MEAN_DECIMALS = 2, 1
# The row of the main arm, written before its label without a space (the colour is the preamble's).
# No tabular spec starts or ends with ``@{}``, so the paint and the rules end at the same place.
HIGHLIGHT = r"\rowcolor{oursrow}"
MIDRULE = r"\midrule"
# The heading of the block of control arms in the tables that list every arm of the COCO profile:
# the models with fewer images per caption than the main arm.
CONTROL_HEADING = "Variants with fewer images"
# The heading of the block of the main arm's variants.
VARIANT_HEADING = f"Variants of {method_title(MAIN)}"


@dataclass(frozen=True)
class Metric:
    """A metric as the tables name it: the short column header of the main paper, the name of the
    supplement's tables, the official name of the readings (``results_long``) and the name the
    published numbers (``literature.csv``) carry."""

    header: str
    name: str
    native: str
    published: str


METRICS = (
    Metric("B@4", "B@4", "Bleu_4", "BLEU-4"),
    Metric("M", "METEOR", "METEOR", "METEOR"),
    Metric("R", "ROUGE-L", "ROUGE_L", "ROUGE-L"),
    Metric("C", "CIDEr", "CIDEr", "CIDEr"),
    Metric("S", "SPICE", "SPICE", "SPICE"),
)
CIDER = METRICS[3]


def metric(published: str) -> Metric:
    return next(item for item in METRICS if item.published == published)


def source_title(name: str) -> str:
    """The display name of a caption source or a test benchmark."""
    return SOURCE_TITLES.get(name) or benchmark_spec(name).title


def seed_count(ctx: BuildContext) -> int:
    """The number of training seeds every fit of the paper's captioner has (the tables of the
    paper are means over them; every profile has the same count)."""
    counts = {len(entry.seeds) for _, entry in ctx.fits() if entry.captioner == MAIN_CAPTIONER}
    if len(counts) != 1:
        raise ReportError(
            f"The profiles train {sorted(counts)} seeds, the tables say 'mean of N seeds' for all",
            repair="Train every profile of the study with the same seeds",
        )
    return counts.pop()


def seeds_of(ctx: BuildContext) -> list[int]:
    """The training seeds of the paper's captioner (the same in every profile), in order."""
    seed_count(ctx)
    return sorted(next(entry.seeds for _, entry in ctx.fits() if entry.captioner == MAIN_CAPTIONER))


def number(value: float, decimals: int, *, sign: bool = False, thousands: bool = False) -> str:
    """A number as the paper prints it: fixed decimals, a minus as ``\\ensuremath{-}``, an optional
    plus and thousands separators; a value that rounds to zero has no sign."""
    return Format(decimals, sign=sign, thousands=thousands).printed(value)


def alignment(record: Row) -> str:
    """The mean round-trip score of an arm's pairs (``mean_score`` of ``pairs``), three decimals;
    ``--`` for pairs that carry none (the source's own pairs)."""
    return MISSING if record["mean_score"] is None else number(record["mean_score"], 3)


def audited(
    audit: Sequence[Row], table: str, arm: str, stratum: str, label: str, source: str
) -> str:
    """The mean Q-Judger score of a stratum of an arm's sampled pairs in a caption source."""
    found = pick(
        table, audit, label, source_title(source), profile=source, arm=arm, stratum=stratum
    )
    return number(found["mean"], 1)


def written(name: str, text: str) -> Built:
    """The one file of a table output: ``tables/<name>.tex``."""
    return Built(texts={f"tables/{name}.tex": text})


def table_of(ctx: BuildContext, name: str) -> list[Row]:
    """A tidy table or an input table built before the table that reads it."""
    if name not in ctx.tables:
        raise ReportError(
            f"The table {name} is read by a table of the paper before it is built",
            repair="Order the outputs of report/manifest.py so that a table follows the tables "
            "it reads",
        )
    return ctx.tables[name]


def pick(table: str, rows: Sequence[Row], row: str, column: str, **where: Any) -> Row:
    """The one row of ``rows`` whose fields equal ``where`` (a ``MissingCellError`` for none or
    several)."""
    found = [item for item in rows if all(item.get(key) == value for key, value in where.items())]
    if len(found) != 1:
        raise MissingCellError(table, row, column, where=f"{len(found)} rows with {where}")
    return found[0]


@dataclass(frozen=True)
class Readings:
    """The readings of ``results_long`` by (profile, captioner, arm, domain, seed, metric)."""

    index: dict[tuple, float] = field(repr=False)

    @classmethod
    def of(cls, rows: Sequence[Row]) -> Readings:
        keys = ("profile", "captioner", "arm", "domain", "seed", "metric")
        return cls({tuple(row[key] for key in keys): row["value"] for row in rows})

    def points(
        self,
        table: str,
        row: str,
        column: str,
        *,
        profile: str,
        captioner: str,
        arm: str,
        domain: str,
        metric: str,
        seed: int | str = "mean",
    ) -> float:
        """The reading in points (native x 100): the mean over the seeds, or one seed's."""
        key = (profile, captioner, arm, domain, seed, metric)
        if key not in self.index:
            raise MissingCellError(
                table,
                row,
                column,
                where=f"no reading of {profile}/{captioner}/{arm} on {domain}, {metric}, "
                f"seed {seed}",
            )
        return POINTS * self.index[key]


# ---- the published rows ------------------------------------------------------------------------


@dataclass(frozen=True)
class Published:
    """A row of ``literature.csv`` as a table prints it: a method of a table with the numbers it
    reports, by (setting, metric)."""

    order: int
    group: str
    label: str
    indent: int
    cite: str
    retrieval: bool
    values: dict[tuple[str, str], float]

    def name(self) -> str:
        """The row label: the method, the mark of a method that retrieves at inference time and
        its ``\\cite``."""
        mark = RETRIEVAL if self.retrieval else ""
        return f"{escape(self.label)}{mark}{cite(self.cite)}"

    def value(self, setting: str, published_metric: str) -> float | None:
        return self.values.get((setting, published_metric))


def published_rows(literature: Sequence[Row], table: str) -> list[Published]:
    """The published methods of one table of the paper, in the order of the table."""
    grouped: dict[tuple, Published] = {}
    for row in literature:
        if row["table"] != table:
            continue
        identity = ("order", "group", "label", "indent", "cite", "retrieval")
        key = tuple(row[name] for name in identity)
        if key not in grouped:
            grouped[key] = Published(
                order=row["order"],
                group=row["group"],
                label=row["label"],
                indent=row["indent"],
                cite=row["cite"],
                retrieval=bool(row["retrieval"]),
                values={},
            )
        grouped[key].values[(row["setting"], row["metric"])] = row["value"]
    return sorted(grouped.values(), key=lambda item: item.order)


# ---- marks and the shell of a table ------------------------------------------------------------


def mark(
    values: Sequence[Sequence[float | None]],
    decimals: int | Sequence[int],
    *,
    groups: Sequence[Sequence[int]] | None = None,
    second: bool = True,
) -> list[list[str]]:
    """The cells of a table body: in each column (and each group of rows) the best value after
    rounding in bold and the second best underlined (not if ``second`` is off); values equal after
    rounding share a mark; a value that is ``None`` is ``--``. The ranking is over the printed
    numbers, so a tie that the print hides is a tie."""
    rows, columns = len(values), len(values[0]) if values else 0
    groups = groups or [list(range(rows))]
    cells = [[MISSING] * columns for _ in range(rows)]
    for column in range(columns):
        places = decimals if isinstance(decimals, int) else decimals[column]
        for group in groups:
            rounded = {
                index: round(values[index][column], places)
                for index in group
                if values[index][column] is not None
            }
            ranked = sorted(set(rounded.values()), reverse=True)
            for index, value in rounded.items():
                text = number(value, places, thousands=True)
                if value == ranked[0]:
                    text = bold(text)
                elif second and len(ranked) > 1 and value == ranked[1]:
                    text = underline(text)
                cells[index][column] = text
    return cells


def column_spec(sizes: Sequence[int]) -> str:
    """``l`` and one block of ``c`` columns per group (``l ccccc ccccc``)."""
    return "l " + " ".join("c" * size for size in sizes)


def grouped_header(first: str, groups: Sequence[tuple[str, Sequence[str]]]) -> list[str]:
    """The two header lines of a table with column groups: the first column's title spanning both
    lines, each group's title over its columns with a rule under it, then the column headers."""
    top = [rf"\multirow{{2}}{{*}}{{{first}}}"]
    rules, start = [], 2
    for position, (title, headers) in enumerate(groups):
        size = len(headers)
        top.append(rf"\multicolumn{{{size}}}{{c}}{{{title}}}")
        trim = "l" if position == len(groups) - 1 else "lr"
        rules.append(rf"\cmidrule({trim}){{{start}-{start + size - 1}}}")
        start += size
    labels = [header for _, headers in groups for header in headers]
    return [" & ".join(top) + r" \\", "".join(rules), " & " + " & ".join(labels) + r" \\", MIDRULE]


def tight(columns: str, gap: int = 4) -> str:
    """The column spec of a table that must fit one column of a two-column
    page: one letter per column (``lccc``), ``gap`` points between columns instead of twice the
    page's ``\\tabcolsep``."""
    between = rf"@{{\hspace{{{gap}pt}}}}"
    return between.join(columns)


def shaded(arm: str, line: str) -> str:
    """``line`` with the colour of the main arm's row when ``arm`` is the main arm."""
    return (HIGHLIGHT if arm == MAIN else "") + line


def tabular(spec: str, lines: Sequence[str]) -> str:
    """The text of a ``tabular`` (no float): the rules and ``lines`` between them."""
    shell = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *lines]
    return "\n".join([*shell, r"\bottomrule", r"\end{tabular}"]) + "\n"
