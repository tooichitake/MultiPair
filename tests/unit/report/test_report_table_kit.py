"""The pieces of the tables: the best and second-best marks, the number format, the published rows,
the readings in points and the arms the tables derive from the registry."""

from __future__ import annotations

import pytest

from caption_curation.registry import MAIN_METHOD, METHOD_NAMES, method_title
from caption_curation.report import paper_layout, table_arms, table_kit
from caption_curation.report.errors import MissingCellError, ReportError
from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records
from caption_curation.report.table_kit import Readings, mark, number, pick, published_rows
from fakes.profiles import CONTROL_ARMS

BOLD, UNDER = r"\textbf{%s}", r"\underline{%s}"


def test_the_best_value_of_a_column_is_bold_and_the_second_best_underlined() -> None:
    cells = mark([[1.0, 5.0], [3.0, 5.0], [2.0, 4.0]], 1)
    assert cells == [
        ["1.0", r"\textbf{5.0}"],
        [r"\textbf{3.0}", r"\textbf{5.0}"],
        [r"\underline{2.0}", r"\underline{4.0}"],
    ]


def test_the_ranking_is_over_the_printed_numbers_and_ties_share_a_mark() -> None:
    # 104.04 and 104.01 are both 104.0: the best, shared; 103.96 is 104.0 too; 103.8 the second
    cells = mark([[104.04], [104.01], [103.96], [103.8], [103.0]], 1)
    assert [cell for (cell,) in cells] == [
        r"\textbf{104.0}",
        r"\textbf{104.0}",
        r"\textbf{104.0}",
        r"\underline{103.8}",
        "103.0",
    ]


def test_a_number_that_is_not_reported_is_two_dashes_and_does_not_count() -> None:
    cells = mark([[None], [2.0], [1.0]], 1)
    assert [cell for (cell,) in cells] == ["--", r"\textbf{2.0}", r"\underline{1.0}"]
    assert mark([[None], [None]], 1) == [["--"], ["--"]]


def test_the_marks_can_be_per_group_of_rows_and_the_second_best_can_be_left_out() -> None:
    values = [[1.0], [2.0], [10.0], [20.0]]
    cells = mark(values, 0, groups=[[0, 1], [2, 3]])
    assert [cell for (cell,) in cells] == [
        r"\underline{1}",
        r"\textbf{2}",
        r"\underline{10}",
        r"\textbf{20}",
    ]
    assert [cell for (cell,) in mark(values, 0, second=False)] == ["1", "2", "10", r"\textbf{20}"]


def test_each_column_has_its_own_decimals_and_thousands_are_grouped() -> None:
    cells = mark([[12345.6, 0.123]], [0, 2])
    assert cells == [[r"\textbf{12\,346}", r"\textbf{0.12}"]]
    assert mark([[1234.56]], 0) == [[r"\textbf{1235}"]]  # four digits: no separator


def test_a_number_prints_with_the_papers_signs() -> None:
    assert number(-0.5, 1) == r"\ensuremath{-}0.5"
    assert number(1.5, 1, sign=True) == "+1.5"
    assert number(-0.04, 1, sign=True) == "0.0"  # rounds to zero: no sign
    assert number(1234567, 0, thousands=True) == r"1\,234\,567"
    assert number(-61008.5, 1, thousands=True) == r"\ensuremath{-}61\,008.5"
    assert number(5000, 0, thousands=True) == "5000"


def test_the_published_rows_of_a_table_are_grouped_and_ordered_and_named_for_the_table() -> None:
    def line(order, label, setting, metric, value, **fields):
        return {
            "table": "indomain",
            "group": "g",
            "order": order,
            "label": label,
            "indent": 0,
            "cite": label.lower(),
            "venue": "V'25",
            "retrieval": 0,
            "captioner": "",
            "setting": setting,
            "metric": metric,
            "value": value,
            "note": "",
        } | fields

    literature = [
        line(2, "B", "coco", "CIDEr", 2.0, retrieval=1),
        line(1, "A", "coco", "CIDEr", 1.0),
        line(1, "A", "coco", "SPICE", 0.5),
        line(3, "C", "coco", "CIDEr", 3.0, indent=1, captioner="PCM-Net", venue=None),
        line(4, "D & E", "coco", "CIDEr", 4.0, captioner="Other", venue=""),
        line(5, "Z", "coco", "CIDEr", 9.0, table="sources"),
        line(6, "F", "coco", "CIDEr", 6.0, note="ViT-L/14"),
    ]
    rows = published_rows(literature, "indomain")
    assert [item.label for item in rows] == ["A", "B", "C", "D & E", "F"]
    assert rows[4].name() == r"F~\cite{f}"  # the note of a row is not printed
    assert rows[0].value("coco", "SPICE") == 0.5 and rows[0].value("coco", "METEOR") is None
    assert rows[0].name() == r"A~\cite{a}"
    assert rows[1].name() == r"B$^{\dagger}$~\cite{b}"
    assert rows[2].name() == r"C~\cite{c}"  # an indented row is named as any other
    assert rows[3].name() == r"D \& E~\cite{d & e}"  # a row of its own method


def test_a_reading_is_in_points_and_a_missing_one_names_the_cell(records: Records) -> None:
    from caption_curation.report import tidy_results

    rows = tidy_results.results_long(BuildContext(records)).tables["results_long"]
    readings = Readings.of(rows)
    one = {"profile": "coco", "captioner": "pcmnet", "arm": "sync", "domain": "coco"}
    mean = [r for r in rows if r["seed"] == "mean" and r["metric"] == "CIDEr"]
    native = next(r["value"] for r in mean if all(r[k] == v for k, v in one.items()))
    assert readings.points("t", "row", "col", **one, metric="CIDEr") == pytest.approx(100 * native)
    seed = next(r for r in rows if r["seed"] == 1234 and r["metric"] == "CIDEr")
    first = {k: seed[k] for k in ("profile", "captioner", "arm", "domain")}
    assert readings.points("t", "row", "col", **first, metric="CIDEr", seed=1234) == (
        pytest.approx(100 * seed["value"])
    )
    with pytest.raises(MissingCellError) as caught:
        readings.points(
            "tab_x", "the row", "the column", **{**one, "arm": "nowhere"}, metric="CIDEr"
        )
    assert "tab_x" in str(caught.value) and "the row" in str(caught.value)
    assert "the column" in str(caught.value) and "nowhere" in str(caught.value)


def test_a_cell_needs_exactly_one_row() -> None:
    rows = [{"arm": "a", "v": 1}, {"arm": "a", "v": 2}, {"arm": "b", "v": 3}]
    assert pick("t", rows, "row", "col", arm="b")["v"] == 3
    for arm in ("a", "c"):  # two rows, none
        with pytest.raises(MissingCellError):
            pick("t", rows, "row", "col", arm=arm)


def test_a_table_read_before_it_is_built_is_an_error(records: Records) -> None:
    with pytest.raises(ReportError, match="before it is built"):
        table_kit.table_of(BuildContext(records), "audit")


def test_the_header_of_a_table_with_groups_has_a_rule_under_each_group() -> None:
    lines = table_kit.grouped_header("Method", [("A", ["x", "y"]), ("B", ["x", "y", "z"])])
    assert lines == [
        r"\multirow{2}{*}{Method} & \multicolumn{2}{c}{A} & \multicolumn{3}{c}{B} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
        r" & x & y & x & y & z \\",
        r"\midrule",
    ]
    assert table_kit.column_spec([2, 3]) == "l cc ccc"


# ---- the arms of the tables, from the registry --------------------------------------------------


def test_a_variant_and_a_control_are_labelled_by_their_names_in_the_paper() -> None:
    assert table_arms.block_label("repair_no_reuse") == "w/o reuse penalty"
    assert table_arms.block_label("repair_random") == table_arms.title("repair_random")
    assert table_arms.block_label("repair_related1") == "Up to one related image"
    assert table_arms.block_label("repair_related2") == "Up to two related images"


def test_a_row_label_is_the_registry_title_escaped_and_a_refinement_is_indented() -> None:
    # the paper's own names where they differ from the registry's titles
    assert table_arms.title("repair_all") == "All captions re-rendered"
    assert table_arms.title("repair_sd14") == "SD v1.4 generator"
    assert table_arms.title("repair_no_render") == "Multi-image pairing, original pool"
    assert table_arms.title("repair_argmax") == "SynC on the extended pool"
    assert table_arms.refinement(paper_layout.PCMNET) == method_title(paper_layout.PCMNET)
    assert table_arms.refinement(MAIN_METHOD) == rf"\quad + {method_title(MAIN_METHOD)}"
    assert table_arms.plus(paper_layout.SYNC) == f"+ {method_title(paper_layout.SYNC)}"
    assert paper_layout.FULL == "repair_all"
    # the arms of the study: every registered arm that a profile trains, the control arms (which
    # have a profile and a record of their own) among them, last
    assert paper_layout.CONTROLS == CONTROL_ARMS and set(CONTROL_ARMS) < set(METHOD_NAMES)
    assert table_arms.trained_arms() == tuple(a for a in METHOD_NAMES if a != "flow")
    assert table_arms.trained_arms()[-3:] == CONTROL_ARMS
    assert table_arms.title("repair_related1") == "Up to one related image"
    assert table_arms.title("repair_no_reuse") == "w/o reuse penalty"
