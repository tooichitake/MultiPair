"""The macros: printing, the registered functions, the checks of the registry and of the listing,
and that every macro resolves on a full study."""

from __future__ import annotations

import pytest

from caption_curation.report import macros as registry
from caption_curation.report.errors import MacroError
from caption_curation.report.macro_kit import cell, derived, record, rows, used
from caption_curation.report.numbers import (
    DERIVATIONS,
    MINUS,
    Format,
    Macro,
    check_listing,
    check_macros,
    evaluate,
    macros_tex,
    numbers_row,
)

ROWS = [
    {"t": "a", "k": 1, "v": 0.5},
    {"t": "a", "k": 2, "v": 1.5},
    {"t": "b", "k": 1, "v": None},
]


@pytest.mark.parametrize(
    ("fmt", "value", "printed"),
    [
        (Format(2, scale=100), 1.1211, "112.11"),
        (Format(1, scale=100), -0.003, r"\ensuremath{-}0.3"),
        (Format(2, scale=100), -0.00001, "0.00"),
        (Format(1, scale=100, sign=True), 0.0238, "+2.4"),
        (Format(0, thousands=True), 1106943, r"1\,106\,943"),
        (Format(0, thousands=True), 542401, r"542\,401"),
        (Format(0, thousands=True), 61008, r"61\,008"),
        (Format(0, thousands=True), 5000, "5000"),
        (Format(0, thousands=True), 999, "999"),
        (Format(1, percent=True), 0.5273, r"52.7\%"),
        (Format(0, suffix=r"\%"), 84.94, r"85\%"),
        (Format(0, scale=1e-3, suffix="k"), 200000, "200k"),
        (Format(3), "text", "text"),
    ],
)
def test_a_value_is_printed_as_the_paper_writes_it(fmt: Format, value, printed: str) -> None:
    assert fmt.printed(value) == printed


def test_a_difference_is_the_difference_of_the_values_as_they_are_printed() -> None:
    one = Format(1, scale=100)
    # 112.41 and 109.26 print as 112.4 and 109.3, so the printed difference is 3.1, not 3.15
    assert DERIVATIONS["difference"](1.1241, 1.0926, one) == pytest.approx(0.031)
    assert one.printed(DERIVATIONS["difference"](1.1241, 1.0926, one)) == "3.1"
    assert one.printed(DERIVATIONS["difference"](1.0926, 1.1241, one)) == MINUS + "3.1"


def test_the_registered_functions_do_arithmetic_only() -> None:
    assert DERIVATIONS["difference"](5, 3, Format()) == 2 and DERIVATIONS["total"](1, 2, 3) == 6
    assert DERIVATIONS["share"](1, 4) == 0.25 and DERIVATIONS["ratio"](5, 2) == 2.5
    assert DERIVATIONS["complement"](0.25) == 0.75
    assert DERIVATIONS["smallest"](3, 1, 2) == 1 and DERIVATIONS["largest"](3, 1, 2) == 3
    assert DERIVATIONS["smallest_of"]([3, 1, 2]) == 1 and DERIVATIONS["largest_of"]([3, 1]) == 3
    assert DERIVATIONS["points_over"](1.1211, 112.0, Format(2)) == pytest.approx(0.11)
    assert DERIVATIONS["points_under"](112.0, 1.0973, Format(2)) == pytest.approx(2.27)
    long = [
        {"pictures_per_caption": 1, "long_captions": 10, "samples": 100},
        {"pictures_per_caption": 4, "long_captions": 20, "samples": 300},
    ]
    assert DERIVATIONS["long_sample_share"](long) == pytest.approx((10 + 80) / 400)


def test_a_caption_is_seen_as_often_as_the_steps_times_the_batch_over_the_retained_captions() -> (
    None
):
    assert DERIVATIONS["views_per_caption"](61008, 128, 488160) == pytest.approx(15.997, abs=1e-3)


def test_a_macro_reads_one_row_and_a_derived_one_computes_from_cells() -> None:
    tables = {"t": ROWS}
    assert evaluate(record("a", Format(), "t", "v", t="a", k=2), tables, {}) == 1.5
    total = derived("b", Format(), "total", cell("t", "v", t="a", k=1), cell("t", "v", t="a", k=2))
    assert evaluate(total, tables, {}) == 2.0
    both = derived("c", Format(), "largest_of", rows("t", "v", t="a"))
    assert evaluate(both, tables, {}) == 1.5
    chain = derived("d", Format(), "difference", used("b"), cell("t", "v", t="a", k=1))
    assert evaluate(chain, tables, {"b": 2.0}) == 1.5


@pytest.mark.parametrize(
    ("macro", "message"),
    [
        (record("x", Format(), "missing", "v"), "was not built"),
        (record("x", Format(), "t", "v", t="c"), "0 rows"),
        (record("x", Format(), "t", "v", t="a"), "2 rows"),
        (record("x", Format(), "t", "v", t="b"), "is null"),
        (record("x", Format(), "t", "nope", t="b", k=1), "no column"),
        (derived("x", Format(), "difference", used("y"), used("y")), "not declared"),
        (derived("x", Format(), "largest_of", rows("t", "v")), "has a null"),
    ],
)
def test_a_macro_that_cannot_be_resolved_says_why(macro: Macro, message: str) -> None:
    with pytest.raises(MacroError, match=message):
        evaluate(macro, {"t": ROWS}, {})


@pytest.mark.parametrize(
    ("macros", "message"),
    [
        ([Macro("x", "record", (), Format())], "needs a source field"),
        ([record("x", Format(), "t", "v"), record("x", Format(), "t", "v")], "used twice"),
        ([record("x1", Format(), "t", "v")], "letters only"),
        ([record("x_y", Format(), "t", "v")], "letters only"),
        ([Macro("x", "guess", (cell("t", "v"),), Format())], "kind"),
        ([Macro("x", "derived", (cell("t", "v"),), Format(), "lambda")], "not registered"),
        ([Macro("x", "record", (cell("t", "v"), cell("t", "k")), Format())], "reads one cell"),
    ],
)
def test_the_registry_refuses_a_macro_without_a_source_a_name_twice_or_an_unregistered_function(
    macros: list[Macro], message: str
) -> None:
    with pytest.raises(MacroError, match=message):
        check_macros(macros)


def test_macros_tex_and_numbers_csv_list_the_same_macros_once() -> None:
    macro = record("alpha", Format(1), "t", "v", t="a", k=1)
    listed = [numbers_row(macro, 0.5, {})]
    text = macros_tex(listed)
    assert "\\newcommand{\\alpha}{0.5\\xspace}" in text
    check_listing(text, listed)
    with pytest.raises(MacroError, match="defined without a row"):
        check_listing(text + "\\newcommand{\\beta}{1}\n", listed)
    with pytest.raises(MacroError, match="rows without a definition"):
        check_listing("", listed)
    with pytest.raises(MacroError):
        check_listing(text + text, listed)


def test_a_row_of_numbers_csv_names_its_sources_and_the_hash_of_an_input() -> None:
    macro = derived(
        "gap",
        Format(),
        "difference",
        cell("literature", "value", label="A"),
        cell("results_long", "value", arm="sync"),
    )
    row = numbers_row(macro, 3.0, {"literature.csv": "abc"})
    assert row["kind"] == "derived" and row["derivation"] == "difference"
    assert row["source_file"] == "literature.csv | results_long.csv"
    assert "label=A" in row["source_field"] and "arm=sync" in row["source_field"]
    assert row["input_sha256"] == "abc"


def test_the_registry_is_well_formed_and_names_each_kind() -> None:
    check_macros(registry.MACROS)
    assert {macro.kind for macro in registry.MACROS} == {"record", "input", "history", "derived"}
    assert len(registry.MACROS) > 250


def test_the_distinct_values_of_a_column_are_counted() -> None:
    assert DERIVATIONS["distinct"](["a", "b", "a"]) == 2


def test_a_macro_that_derives_from_a_history_macro_names_the_history_file_it_rests_on() -> None:
    hashes = {"history.csv": "abc"}
    base = derived("base", Format(), "value", cell("history", "value", key="k"))
    row = numbers_row(base, 1.5, hashes)
    assert row["kind"] == "history" and row["input_sha256"] == "abc"
    hashes["base"] = row["input_sha256"]
    chained = derived("gap", Format(), "difference", used("base"), cell("results_long", "value"))
    assert numbers_row(chained, 0.5, hashes)["input_sha256"] == "abc"
    plain = derived("plain", Format(), "value", cell("results_long", "value"))
    assert numbers_row(plain, 1.0, hashes)["input_sha256"] == ""
