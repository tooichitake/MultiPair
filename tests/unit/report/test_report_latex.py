"""The LaTeX helpers of the tables: the escaping of a label and the constructs every table uses."""

from __future__ import annotations

import pytest

from caption_curation.report import latex


@pytest.mark.parametrize(
    ("text", "escaped"),
    [
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        ("$", r"\$"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("\\", r"\textbackslash{}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("100 % renders", r"100 \% renders"),
        ("a_b & c", r"a\_b \& c"),
        ("plain text-1.5", "plain text-1.5"),
    ],
)
def test_every_latex_special_character_of_a_label_is_escaped(text: str, escaped: str) -> None:
    assert latex.escape(text) == escaped


def test_the_escape_of_a_backslash_is_not_escaped_again() -> None:
    # one pass: the braces of \textbackslash{} are the escape's own, the ones of the text are not
    assert latex.escape("\\{") == r"\textbackslash{}\{"
    assert latex.escape(r"\%") == r"\textbackslash{}\%"


def test_a_published_method_is_cited_by_its_number_only() -> None:
    assert latex.cite("sync") == r"~\cite{sync}"


def test_a_row_and_a_heading_end_the_line() -> None:
    assert latex.row(["a", "1.0", "--"]) == r"a & 1.0 & -- \\"
    assert latex.heading(3, "Pairing") == r"\multicolumn{3}{l}{\textit{Pairing}} \\"
    assert latex.bold("1") == r"\textbf{1}" and latex.underline("1") == r"\underline{1}"
