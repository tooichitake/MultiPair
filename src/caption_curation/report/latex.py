"""LaTeX text for the tables of the paper: the escaping of a label and the few constructs every
table uses (bold, underline, the cite of a published method, a table row)."""

from __future__ import annotations

from collections.abc import Sequence

# A number that is not reported (a published method that lacks a metric), printed as ``--``.
MISSING = "--"
MINUS = r"\ensuremath{-}"
# Mark of a published method that retrieves captions or a caption memory at inference time; the
# caption of the table says what it means.
RETRIEVAL = r"$^{\dagger}$"
# Mark of our main arm in the comparison tables: its images come from a second text-to-image model
# (the re-rendered images); the caption of the table says what it means.
SECOND_GENERATOR = r"$^{\ddagger}$"

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "_": r"\_",
    "#": r"\#",
    "$": r"\$",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(text: str) -> str:
    """``text`` as LaTeX text: every special character is written as itself (one pass, so the
    backslash of an escape is not escaped again)."""
    return "".join(_ESCAPES.get(character, character) for character in text)


def bold(text: str) -> str:
    return rf"\textbf{{{text}}}"


def underline(text: str) -> str:
    return rf"\underline{{{text}}}"


def cite(key: str) -> str:
    """``~\\cite{key}``: a published method is named by its citation number only."""
    return rf"~\cite{{{key}}}"


def row(cells: Sequence[str]) -> str:
    """One table row: the cells joined by ``&`` and the row end."""
    return " & ".join(cells) + r" \\"


def heading(columns: int, text: str) -> str:
    """A row of ``columns`` columns that holds ``text`` in italics at the left."""
    return rf"\multicolumn{{{columns}}}{{l}}{{\textit{{{text}}}}} \\"
