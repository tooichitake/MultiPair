"""Fixtures of the report tests: a synthetic study of the paper's profiles and its inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.report.macros import MACROS
from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records
from caption_curation.report.study import Study
from fakes.report_inputs import write_inputs
from fakes.report_tree import TreeWriter, paper_spec


@pytest.fixture(scope="session")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Study]:
    """The records of the paper's study (smoke flag), written once for the whole session; tests
    that change a file copy the tree (``tree``)."""
    root = tmp_path_factory.mktemp("report-study")
    return root, TreeWriter(root, paper_spec()).write()


@pytest.fixture(scope="session")
def inputs(written: tuple[Path, Study], tmp_path_factory: pytest.TempPathFactory) -> Path:
    root, _ = written
    return write_inputs(root, tmp_path_factory.mktemp("report-inputs"), MACROS)


@pytest.fixture
def records(written: tuple[Path, Study], inputs: Path) -> Records:
    return Records(written[1], inputs)


@pytest.fixture
def fresh(tmp_path: Path):
    """Write a new synthetic study (own tree and inputs) and return ``(root, study, inputs)``;
    ``smoke=False`` makes it a formal study of the protocol record ``root/protocol.json``."""

    def make(spec=None, *, smoke: bool = True):
        study = TreeWriter(tmp_path / "tree", spec or paper_spec(), smoke=smoke).write()
        return tmp_path / "tree", study, write_inputs(tmp_path / "tree", tmp_path / "in", MACROS)

    return make


@pytest.fixture(scope="session")
def built(
    written: tuple[Path, Study], inputs: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The report of the synthetic study of the paper, built once (every output)."""
    from caption_curation.report.build import build_report

    out = tmp_path_factory.mktemp("report-out")
    manifest = build_report(written[1], inputs, out)
    assert manifest["not_built"] == {"outputs": {}, "macros": {}}
    return out


@pytest.fixture(scope="session")
def tidy_tables(written: tuple[Path, Study], inputs: Path) -> dict[str, list[dict]]:
    """The tidy tables and the input tables of the synthetic study, built once: what the tables and
    figures of the paper read (a test changes them only by building a new context from a copy)."""
    from caption_curation.report.manifest import OUTPUTS

    ctx = BuildContext(Records(written[1], inputs))
    for output in OUTPUTS:
        if output.name.startswith(("tab_", "fig_")) or output.name == "numbers":
            continue
        built_output = output.builder(ctx)
        ctx.tables.update(built_output.tables | built_output.memory)
    return ctx.tables


@pytest.fixture
def context(records: Records, tidy_tables: dict[str, list[dict]]) -> BuildContext:
    """The tidy tables of the synthetic study in memory, as the tables and figures of the paper read
    them (a test may replace one before it calls a table)."""
    return BuildContext(records, dict(tidy_tables))
