"""Build the stage notebooks (``notebooks/NN_stage.ipynb``) from their sources in ``notebooks/src``.

Sources use the percent format: ``# %%`` starts a code cell, ``# %% [markdown]`` a markdown cell
(its lines keep a leading ``# ``), and ``# %% tags=["parameters"]`` tags the parameter cell that
``caption_curation.run`` overrides. The generated notebooks are never executed in place; executed
copies are saved in each stage's run directory.

    python tools/build_notebooks.py [--check] [NN_stage ...]

Names restrict the build (or the check) to those notebooks; without names every source is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
SOURCES = NOTEBOOKS / "src"
HEADER = re.compile(r"^# %%(?P<markdown> \[markdown\])?(?: tags=(?P<tags>\[.*\]))?\s*$")


def cell_id(path: Path, number: int, source: str) -> str:
    """A cell id that depends on the notebook, the cell's place and its source only, so that
    building twice gives the same file (nbformat's default is a random id)."""
    return hashlib.sha256(f"{path.stem}:{number}:{source}".encode()).hexdigest()[:12]


def parse(path: Path) -> nbformat.NotebookNode:
    cells, kind, tags, lines = [], None, [], []

    def flush() -> None:
        if kind is None:
            return
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            text = "\n".join(
                line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines
            )
            cells.append(nbformat.v4.new_markdown_cell(text, id=cell_id(path, len(cells), text)))
        else:
            source = "\n".join(lines)
            cells.append(
                nbformat.v4.new_code_cell(
                    source,
                    id=cell_id(path, len(cells), source),
                    metadata={"tags": tags} if tags else {},
                )
            )

    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADER.match(line)
        if match:
            flush()
            kind = "markdown" if match["markdown"] else "code"
            tags = json.loads(match["tags"]) if match["tags"] else []
            lines = []
        else:
            lines.append(line)
    flush()
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.update(
        {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        }
    )
    return notebook


def main(argv: list[str] | None = None) -> int:
    """Write (or with ``--check`` compare) the notebooks; 1 when a checked notebook is stale."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when a notebook is out of date")
    parser.add_argument("names", nargs="*", help="notebook stems, e.g. 02_features_assignment")
    args = parser.parse_args(argv)
    stale = []
    sources = sorted(SOURCES.glob("[0-9][0-9]_*.py"))
    if args.names:
        unknown = set(args.names) - {source.stem for source in sources}
        if unknown:
            parser.error(f"unknown notebook sources: {sorted(unknown)}")
        sources = [source for source in sources if source.stem in args.names]
    for source in sources:
        notebook = parse(source)
        target = NOTEBOOKS / f"{source.stem}.ipynb"
        text = nbformat.writes(notebook) + "\n"
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != text:
                stale.append(target.name)
            continue
        target.write_text(text, encoding="utf-8")
        print("wrote", target)
    if stale:
        print("out of date:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
