"""``tools/build_notebooks.py``: build into a directory, ``--check`` detects stale notebooks."""

from __future__ import annotations

import json
import shutil

import pytest

from caption_curation.registry import STAGES, stage_spec
from fakes.paths import REPOSITORY, load_tool


@pytest.fixture
def builder(tmp_path, monkeypatch):
    module = load_tool("build_notebooks")
    sources = tmp_path / "notebooks" / "src"
    sources.mkdir(parents=True)
    for name in ("06_evaluation.py", "07_audit.py"):
        shutil.copy(REPOSITORY / "notebooks" / "src" / name, sources / name)
    monkeypatch.setattr(module, "NOTEBOOKS", tmp_path / "notebooks")
    monkeypatch.setattr(module, "SOURCES", sources)
    return module, tmp_path / "notebooks"


def test_build_then_check(builder):
    module, notebooks = builder
    assert module.main(["--check"]) == 1  # nothing built yet
    assert module.main([]) == 0
    assert module.main(["--check"]) == 0
    notebook = json.loads((notebooks / "06_evaluation.ipynb").read_text())
    parameters = [
        cell for cell in notebook["cells"] if "parameters" in cell["metadata"].get("tags", [])
    ]
    assert len(parameters) == 1 and "CONFIG" in "".join(parameters[0]["source"])
    assert notebook["cells"][0]["cell_type"] == "markdown"


def test_check_detects_a_changed_source(builder):
    module, notebooks = builder
    assert module.main(["06_evaluation", "07_audit"]) == 0
    source = notebooks / "src" / "07_audit.py"
    source.write_text(source.read_text() + "\n# %%\nprint('new cell')\n")
    assert module.main(["--check", "06_evaluation"]) == 0
    assert module.main(["--check"]) == 1
    with pytest.raises(SystemExit):
        module.main(["--check", "99_unknown"])


def test_the_notebooks_of_the_repository_are_built_from_their_sources():
    """A stale notebook (a source edited without rebuilding) fails the suite: the runner executes
    the .ipynb, not the source."""
    module = load_tool("build_notebooks")
    assert module.main(["--check"]) == 0, "run: python tools/build_notebooks.py"
    stems = {path.stem for path in module.SOURCES.glob("[0-9][0-9]_*.py")}
    assert {path.stem for path in module.NOTEBOOKS.glob("*.ipynb")} == stems  # no orphan notebook
    # stages 03 and 04 get their notebooks with their stage code
    assert stems <= {spec.notebook for spec in STAGES}


def test_building_twice_gives_the_same_file():
    module = load_tool("build_notebooks")
    source = module.SOURCES / "01_prepare.py"
    first, second = module.parse(source), module.parse(source)
    assert module.nbformat.writes(first) == module.nbformat.writes(second)
    ids = [cell["id"] for cell in first["cells"]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "source", sorted((REPOSITORY / "notebooks" / "src").glob("[0-9][0-9]_*.py"))
)
def test_a_notebook_run_by_hand_fails_loudly_instead_of_using_a_default_source(source):
    """The runner injects the profile (and the arm of a method stage); a notebook never carries a
    default of its own, and refuses to start on an unset CONFIG."""
    cells = load_tool("build_notebooks").parse(source)["cells"]
    position = next(
        index
        for index, cell in enumerate(cells)
        if "parameters" in cell["metadata"].get("tags", [])
    )
    parameters = cells[position]["source"].splitlines()
    assert parameters[0].startswith("CONFIG = None") and "METHOD = None" in parameters
    guarded = cells[position + 1]["source"]
    method_stage = stage_spec(source.stem[3:]).scope == "arm"
    assert ("assert CONFIG and METHOD," if method_stage else "assert CONFIG,") in guarded
    assert guarded.index("assert CONFIG") < guarded.index("open_context(")
