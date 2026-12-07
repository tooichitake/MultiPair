"""What a builder returns and receives: the tables and texts of an output, and the tables built
before it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .read import Records
from .study import CaptionerEntry, Need, Profile, Study

Row = dict[str, Any]


@dataclass(frozen=True)
class Built:
    """One output's files: tables (written as CSV, by file stem), texts (written as they are,
    by file name below the output directory) and binary files (the PDF of a figure, by file name).
    ``memory`` holds tables the later outputs read and that are not written: the inputs folder's
    tables, which the manifest already names with their SHA-256 (a copy in the output directory
    would be a second copy of the input)."""

    tables: dict[str, list[Row]] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)  # smoke only: item -> why it is left out
    memory: dict[str, list[Row]] = field(default_factory=dict)


@dataclass
class BuildContext:
    """The inputs of a builder: the records of the study and the tables built so far."""

    records: Records
    tables: dict[str, list[Row]] = field(default_factory=dict)

    @property
    def study(self) -> Study:
        return self.records.study

    def fits(self) -> list[tuple[Profile, CaptionerEntry]]:
        return self.study.fits()


@dataclass(frozen=True)
class Output:
    """An output of the manifest: the files it writes, what it needs of the study (a smoke report
    builds it only when the needs are met, a formal report stops when they are not), the kinds of
    record it reads (``read.KINDS``, ``*`` standing for any suffix: the builder is checked against
    them) and its builder. A name in ``files`` may hold placeholders in angle brackets
    (``figures/qual_test<k>.jpg``) when the number of files depends on the picks of the inputs
    folder; the data dictionary spells such files the same way."""

    name: str
    files: tuple[str, ...]
    needs: tuple[Need, ...]
    reads: tuple[str, ...]
    builder: Callable[[BuildContext], Built]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)
