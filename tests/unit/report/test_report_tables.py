"""The LaTeX tables of the paper on the synthetic study: the layout of every table against a golden
file, the highlighted row, the rows and their order, the numbers that are not reported, the error
and the stale-input paths, and the rule that no table module names an arm."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

from caption_curation.registry import (
    CAPTIONER_NAMES,
    CAPTIONERS,
    MAIN_METHOD,
    METHOD_NAMES,
    method_title,
)
from caption_curation.report import (
    paper_layout,
    table_arms,
    tables_analysis,
    tables_content,
    tables_data,
    tables_literature,
    tables_reproduction,
    tables_results,
    tables_sources,
    tables_variants,
)
from caption_curation.report.build import build_report
from caption_curation.report.dictionary_tables import TEX_TABLES
from caption_curation.report.errors import BadInputError, ChangedInputError, MissingCellError
from caption_curation.report.manifest import OUTPUTS
from caption_curation.report.numbers import Format
from caption_curation.report.outputs import BuildContext

GOLDEN = Path(__file__).parent / "golden"
# The configuration section of SynC's retrieval front end is named like the arm; Table S1 reads the
# resolved configuration by section, so this one string is allowed in its module.
CONFIG_SECTION_OF_THE_FRONT_END = "sync"
TABLES = sorted(
    Path(file).stem for output in OUTPUTS for file in output.files if file.startswith("tables/")
)
HIGHLIGHT = r"\rowcolor{oursrow}"
# Every table whose rows are methods shows the main arm's rows shaded (the others have none).
SHADED = {
    "tab_indomain",
    "tab_crossdomain",
    "tab_sources",
    "tab_components",
    "tab_content",
    "tab_design",
    "tab_s_seeds_ablation",
    "tab_s_seeds",
    "tab_s_pairing",
    "tab_s_exposure",
    "tab_v4_audit",
    "tab_viecap",
    "tab_s_viecap",
    "tab_s_selection",
}


def table_text(out: Path, name: str) -> str:
    return (out / "tables" / f"{name}.tex").read_text(encoding="utf-8")


def test_the_tables_of_the_manifest_are_the_tables_of_the_dictionary_and_the_goldens() -> None:
    assert set(TABLES) == set(TEX_TABLES)
    assert {path.stem for path in GOLDEN.glob("*.tex")} == set(TABLES)
    assert len(TABLES) == len(set(TABLES)) == 20


@pytest.mark.parametrize("name", TABLES)
def test_a_table_is_its_golden_file(built: Path, name: str) -> None:
    text = table_text(built, name)
    golden = GOLDEN / f"{name}.tex"
    if os.environ.get("REPORT_UPDATE_GOLDEN"):
        GOLDEN.mkdir(exist_ok=True)
        golden.write_text(text, encoding="utf-8")
    assert text == golden.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", TABLES)
def test_a_table_is_a_tabular_without_float_and_shades_only_the_main_arm(
    built: Path, name: str
) -> None:
    text = table_text(built, name)
    lines = text.splitlines()
    assert lines[0].startswith(r"\begin{tabular}{") and lines[-1] == r"\end{tabular}"
    assert r"\toprule" in lines and r"\bottomrule" in lines and r"\begin{table" not in text
    shaded = [line for line in lines if line.startswith(HIGHLIGHT)]
    assert bool(shaded) == (name in SHADED)
    expected = table_arms.title(MAIN_METHOD)
    if name == "tab_s_selection":  # the main arm's ordering, named by what it is
        assert [line.split(" & ")[0] for line in shaded] == [
            HIGHLIGHT + "Priority groups, rank-sum order"
        ]
    elif name != "tab_s_exposure":  # its rows after the first have no label
        assert all(expected in line for line in shaded)
    # no outer ``@{}``: the rules and the paint of a row end at the same place
    spec = lines[0].removeprefix(r"\begin{tabular}{")
    assert not spec.startswith("@{") and not spec.endswith("@{}")
    assert HIGHLIGHT not in text or r"@{\hspace" not in text


def test_the_rows_of_a_table_are_the_arms_in_the_order_of_the_block(built: Path) -> None:
    pairing = table_text(built, "tab_s_pairing")
    titles = [
        line.split(" & ")[0].removeprefix(HIGHLIGHT)
        for line in pairing.splitlines()
        if " & " in line and not line.startswith("Method")
    ]
    ordered = [table_arms.block_label(arm) for arm in table_arms.BLOCK]
    assert titles == ordered and set(table_arms.BLOCK) == set(METHOD_NAMES) - {"flow"}


def test_the_pairing_table_prints_the_round_trip_score_and_the_images_per_caption(
    built: Path, context: BuildContext
) -> None:
    pairs = {row["arm"]: row for row in context.tables["pairs"] if row["profile"] == "coco"}
    assert pairs[paper_layout.PCMNET]["mean_score"] is None  # its pairs carry no score
    wide = {
        line.split(" & ")[0].removeprefix(HIGHLIGHT).strip(): line.split(" & ")
        for line in table_text(built, "tab_s_pairing").splitlines()
        if " & " in line
    }
    for arm, row in pairs.items():
        cells = wide[table_arms.block_label(arm)]
        assert cells[2] == f"{row['pairs_per_caption']:.2f}"
        assert cells[3] == f"{row['images_per_caption']:.2f}"
        assert cells[7] == ("--" if row["reuse_weight"] is None else f"{row['reuse_weight']:.3f}")
        assert cells[8] == ("--" if row["mean_score"] is None else f"{row['mean_score']:.3f}")


def test_the_design_table_has_the_gain_and_the_pool_use_of_every_variant(
    built: Path, context: BuildContext
) -> None:
    selection = {
        row["arm"]: row
        for row in context.tables["selection"]
        if row["profile"] == "coco" and row["group"] == "all"
    }
    pairs = {row["arm"]: row for row in context.tables["pairs"] if row["profile"] == "coco"}
    lines = [line for line in table_text(built, "tab_design").splitlines() if " & " in line]
    header, body = lines[0].split(" & "), lines[1:]
    assert header[1:5] == [
        r"Re-rendered (\%)",
        "Alignment gain",
        r"Pool images used (\%)",
        "Largest reuse",
    ]
    assert len(body) == len(paper_layout.DESIGN_ARMS)
    for line, arm in zip(body, paper_layout.DESIGN_ARMS, strict=True):
        cells = line.strip().split(" & ")
        gain = selection[arm]["group_mean_gain"]  # the unit of the gain figure, three decimals
        assert cells[2] == f"{gain:.3f}".replace("-", r"\ensuremath{-}")
        assert cells[3] == f"{100 * pairs[arm]['pool_used_share']:.1f}"


def test_the_sources_table_has_the_gains_on_the_source_own_test_set(
    built: Path, context: BuildContext
) -> None:
    lines = table_text(built, "tab_pairs_sources").splitlines()
    gains = [line.split(" & ") for line in lines if " over " in line]
    assert [line[0] for line in gains] == [
        f"{table_arms.title(paper_layout.SYNC)} over {table_arms.title(paper_layout.PCMNET)}",
        f"{table_arms.title(MAIN_METHOD)} over {table_arms.title(paper_layout.SYNC)}",
    ]
    assert all(len(line) == 1 + len(paper_layout.PAPER_SOURCES) for line in gains)
    results = {
        (row["profile"], row["arm"], row["domain"]): row["value"]
        for row in context.tables["results_long"]
        if row["captioner"] == "pcmnet" and row["seed"] == "mean" and row["metric"] == "CIDEr"
    }
    for column, source in enumerate(paper_layout.PAPER_SOURCES, start=1):
        test = paper_layout.OWN_TEST[source]
        expected = 100 * (
            results[source, MAIN_METHOD, test] - results[source, paper_layout.SYNC, test]
        )
        printed = gains[1][column].removesuffix(r" \\").replace(r"\ensuremath{-}", "-")
        assert float(printed) == pytest.approx(expected, abs=0.06)


def test_the_sources_table_has_one_quantity_per_block_and_a_method_per_row(built: Path) -> None:
    """Every block heading names a quantity and every row under it a method (or a comparison)."""
    lines = table_text(built, "tab_pairs_sources").splitlines()
    blocks: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith(r"\multicolumn"):
            heading = line.split(r"\textit{", 1)[1].split("}}", 1)[0]
            blocks[heading] = []
        elif " & " in line and blocks:
            blocks[list(blocks)[-1]].append(line.split(" & ")[0])
    sync, main = table_arms.title(paper_layout.SYNC), table_arms.title(MAIN_METHOD)
    assert list(blocks) == [
        r"Pool images used (\%)",
        "Images per caption",
        r"Captions with one image (\%)",
        "Q-Judger score",
        "CIDEr gain on the main test set",
    ]
    assert blocks[r"Pool images used (\%)"] == [sync, main]
    assert blocks["Images per caption"] == [main]
    assert blocks[r"Captions with one image (\%)"] == [main]
    assert blocks["Q-Judger score"] == [table_arms.title(arm) for arm in paper_layout.CORE]


def test_the_derived_settings_table_has_one_row_per_rule_and_one_column_per_source(
    built: Path, context: BuildContext
) -> None:
    text = table_text(built, "tab_s_derived")
    assert "Fixed for every" not in text and r"\multicolumn" not in text
    header, *body = [line for line in text.splitlines() if line.count(" & ") == 4]
    assert header.startswith(" & ")  # the rows are derived values, not settings: no column name
    assert len(body) == 5 and body[0].startswith("Admissibility threshold")
    assert body[4].startswith(r"Leave-one-out $R^{2}$ of the gain predictor & ")
    pairs = {row["profile"]: row for row in context.tables["pairs"] if row["arm"] == MAIN_METHOD}
    cells = body[2].removesuffix(r" \\").split(" & ")
    assert cells[1:] == [
        f"{pairs[source]['reuse_weight']:.3f}" for source in paper_layout.PAPER_SOURCES
    ]


def test_the_related_table_prints_the_similarities_of_each_source_and_dashes_for_the_redraw(
    built: Path, context: BuildContext
) -> None:
    views = {(row["profile"], row["kind"]): row for row in context.tables["view_similarity"]}
    views |= {  # two captions of one photograph: the sources whose captions were written for them
        (row["profile"], row["measure"]): {"mean_similarity": row["value"]}
        for row in context.tables["same_photo"]
        if row["measure"] == "caption_similarity"
    }
    lines = [
        line.removesuffix(r" \\").split(" & ")
        for line in table_text(built, "tab_related").splitlines()
        if " & " in line
    ][1:]
    assert len(lines) == 8
    kinds = (
        "caption_related",
        "caption_similarity",
        "caption_random",
        "own_related_sd",
        "redrawn",
        "own_related_mixed",
        "rendered_original",
        "unrelated",
    )
    assert lines[kinds.index("redrawn")][0] == "Original and SD v1.4 re-rendering"
    for cells, kind in zip(lines, kinds, strict=True):
        for source, cell in zip(paper_layout.PAPER_SOURCES, cells[1:], strict=True):
            if (source, kind) in views:
                assert cell == Format(2).printed(views[source, kind]["mean_similarity"])
            else:
                assert cell == "--" and (
                    (kind == "redrawn" and source != "coco")
                    or (kind == "caption_similarity" and source in ("cc3m", "ss1m"))
                )


def test_the_sources_table_marks_only_our_own_rows(context: BuildContext) -> None:
    """The published rows were trained on other caption sets: a published number above ours is
    printed plain and ours are ranked among themselves."""
    literature = [
        {**row, "value": 999.0} if row["table"] == "sources" and row["label"] == "DeCap" else row
        for row in context.tables["literature"]
    ]
    ctx = BuildContext(context.records, {**context.tables, "literature": literature})
    lines = tables_literature.tab_sources(ctx).texts["tables/tab_sources.tex"].splitlines()
    published = [line for line in lines if line.startswith("DeCap")]
    assert published and all(
        r"\textbf" not in line and r"\underline" not in line for line in published
    )
    ours = [line for line in lines if line.startswith(("PCM-Net", r"\quad + ", HIGHLIGHT))]
    assert any(r"\textbf" in line for line in ours)


def test_an_indented_published_row_stops_the_result_tables(context: BuildContext) -> None:
    """A published method trained on our baseline captioner is no row of the result tables: an
    indented row of the literature is a bad input, not a row under PCM-Net."""
    literature = [
        {**row, "indent": 1} if row["table"] == "indomain" and row["label"] == "DeCap" else row
        for row in context.tables["literature"]
    ]
    assert any(row["indent"] for row in literature)
    ctx = BuildContext(context.records, {**context.tables, "literature": literature})
    with pytest.raises(BadInputError, match=r"DeCap"):
        tables_literature.tab_indomain(ctx)


def test_a_number_the_literature_does_not_report_is_two_dashes(built: Path) -> None:
    lines = table_text(built, "tab_indomain").splitlines()
    decap = next(line for line in lines if line.startswith("DeCap"))
    assert " & -- & " in decap  # no ROUGE-L
    recap = next(line for line in lines if line.startswith("ReCap"))
    assert recap.count("--") == 2  # no ROUGE-L on COCO and on Flickr30k


def test_the_reproduction_table_holds_reported_and_reproduced_numbers_with_one_decimal(
    built: Path, context: BuildContext
) -> None:
    text = table_text(built, "tab_reproduction")
    assert r"\star" not in text and "ViT-L/14" not in text
    body = [line for line in text.splitlines() if r"\Rightarrow" in line]
    assert len(body) == 4 + 2 and all(line.count(" & ") == 4 for line in body)
    assert text.count(r"\midrule") == 2 and r"\multicolumn{5}{l}{\textit{SYN-ViECap}}" in text
    for line in body:
        for cell in line.split(" & ")[1:]:
            number = cell.removesuffix(r" \\")
            assert number == "--" or len(number.split(".")[1]) == 1
    ctx = BuildContext(context.records, {k: v for k, v in context.tables.items() if k != "history"})
    assert tables_reproduction.tab_reproduction(ctx).texts["tables/tab_reproduction.tex"] == text


def test_the_hyperparameters_print_the_values_of_the_resolved_configuration(built: Path) -> None:
    text = table_text(built, "tab_hyperparameters")
    for expected in (
        r"FLUX.2-klein-4B~\cite{flux}, 8-bit floating-point weights, 4 steps, no guidance",
        "40\\% of the captions",
        "5000 uniformly sampled captions",  # four digits: no separator (IEEE)
        "first 7.37\\% of the captions",
        r"among the 13.5\% with the lowest $s^{\star}(c)$",
        r"Reuse weight $w^{\star}$ & knee point, 0.036 on COCO",
        r"$\ell$ from the budget, words separated by white space, $\ell=11$ on COCO",
        r"Adam~\cite{adam}, $\beta_1=0.6$",
        r"$\epsilon=5\times10^{-9}$",
        r"warm-up schedule of the Transformer~\cite{transformer}, 2500 warm-up steps",
        r"original recipe: 10\,000",  # the published recipe, from literature.csv
        "1234, 1235, and 1236",  # the serial comma
        r"Training of PCM-Net",
        r"Training of SYN-ViECap",
        "over the 80 COCO categories on COCO and the 1848 Visual Genome",  # preparation records
        r"Visual Genome, COCO, and Open Images~\cite{openimages} objects",
        "at least 0.4 on COCO and 0.2 on Flickr30k and NoCaps",
    ):
        assert expected in text, expected


# ---- the error paths --------------------------------------------------------------------------


def without(context: BuildContext, table: str, **fields) -> BuildContext:
    """``context`` without the rows of ``table`` whose fields equal ``fields``."""
    kept = [
        row
        for row in context.tables[table]
        if not all(row.get(key) == value for key, value in fields.items())
    ]
    return BuildContext(context.records, {**context.tables, table: kept})


@pytest.mark.parametrize(
    ("builder", "table", "gone", "row", "column"),
    [
        (
            tables_literature.tab_indomain,
            "results_long",
            {"profile": "flickr30k", "arm": MAIN_METHOD, "domain": "flickr30k"},
            table_arms.refinement(MAIN_METHOD),
            "Flickr30k",
        ),
        (
            tables_variants.tab_components,
            "results_long",
            {"profile": "coco", "arm": "repair_no_render", "domain": "nocaps"},
            table_arms.title("repair_no_render"),
            "NoCaps",
        ),
        (
            tables_content.tab_content,
            "spice_parts",
            {"profile": "coco", "arm": "repair_no_render", "category": "Color", "seed": "mean"},
            "+ multi-image pairing",
            "Color",
        ),
        (
            tables_results.tab_s_seeds,
            "results_long",
            {"profile": "cc3m", "arm": "sync", "seed": 1235},
            table_arms.plus("sync"),
            "seed 1235",
        ),
        (
            tables_sources.tab_pairs_sources,
            "audit",
            {"profile": "coco", "arm": MAIN_METHOD, "stratum": "sample"},
            table_arms.title(MAIN_METHOD),
            "COCO",
        ),
        (
            tables_data.tab_s_pairing,
            "pairs",
            {"profile": "coco", "arm": "repair_sd14"},
            table_arms.title("repair_sd14"),
            "pairs",
        ),
        (
            tables_analysis.tab_s_selection,
            "orderings",
            {"ordering": "oracle"},
            "Oracle",
            "ordering",
        ),
        (
            tables_reproduction.tab_reproduction,
            "results_long",
            {"profile": "flickr30k", "arm": "sync", "domain": "coco"},
            table_arms.title("sync"),
            "COCO",
        ),
    ],
)
def test_a_cell_without_a_record_stops_the_table_and_names_the_table_the_row_and_the_column(
    context: BuildContext, builder, table: str, gone: dict, row: str, column: str
) -> None:
    with pytest.raises(MissingCellError) as caught:
        builder(without(context, table, **gone))
    message = str(caught.value)
    assert builder.__name__ in message and row in message and column in message


def test_a_table_that_needs_a_published_row_the_inputs_lack_stops(context: BuildContext) -> None:
    literature = [
        row
        for row in context.tables["literature"]
        if not (row["table"] == "indomain" and row["label"] == "SynC")
    ]
    ctx = BuildContext(context.records, {**context.tables, "literature": literature})
    with pytest.raises(MissingCellError, match=r"SynC"):
        tables_reproduction.tab_reproduction(ctx)


def test_a_changed_literature_stops_the_build_that_would_overwrite_the_tables(fresh) -> None:
    root, study, inputs = fresh()
    out = root / "out"
    build_report(study, inputs, out)
    before = table_text(out, "tab_indomain")
    path = inputs / "literature.csv"
    path.write_text(path.read_text().replace("24.7", "24.8"), encoding="utf-8")
    with pytest.raises(ChangedInputError, match=r"literature\.csv"):
        build_report(study, inputs, out)
    assert table_text(out, "tab_indomain") == before  # nothing was written
    (out / "manifest.json").unlink()
    build_report(study, inputs, out)
    assert "24.8" in table_text(out, "tab_indomain")


# ---- no table module names an arm or a captioner ------------------------------------------------


def string_constants(path: Path) -> set[str]:
    """The strings a module's code writes (not its docstrings)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    }


def test_no_table_module_spells_an_arm_a_captioner_or_a_title() -> None:
    package = Path(tables_data.__file__).parent
    modules = [*package.glob("tables_*.py"), package / "table_kit.py", package / "table_arms.py"]
    assert len(modules) == 14
    names = {*METHOD_NAMES, *CAPTIONER_NAMES}
    titles = {method_title(arm) for arm in METHOD_NAMES} | {spec.title for spec in CAPTIONERS}
    for path in modules:
        constants = string_constants(path)
        if path.name.startswith("tables_hyperparameter"):  # reads the configuration by its section
            constants -= {CONFIG_SECTION_OF_THE_FRONT_END}
        assert not constants & names, f"{path.name} spells {sorted(constants & names)}"
        words = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", " ".join(constants)))
        assert not words & titles, f"{path.name} spells {sorted(words & titles)}"
