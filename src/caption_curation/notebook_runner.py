"""Execute a stage notebook with injected parameters and record how it ended.

The executed copy is a stage record. A failed run (a dead kernel or a failed cell) saves
the notebook with a markdown cell that names the cause, appends a ``notebook_failed`` record with
the original exception and the cgroup memory counters to ``invocations.jsonl`` and raises
``NotebookError``. The notebook runs in a kernel that is this very interpreter on this checkout's
``src``; no Research Toolkit or plugin is needed.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .context import RunContext
from .registry import stage_spec
from .utils import memory

if TYPE_CHECKING:
    from nbclient import NotebookClient
    from nbformat import NotebookNode

logger = logging.getLogger(__name__)


def kernel_spec(directory: Path, root: Path) -> str:
    """A transient kernelspec that starts this very interpreter on this checkout's ``src``."""
    name = "caption-curation-current"
    spec = directory / "kernels" / name
    spec.mkdir(parents=True, exist_ok=True)
    python_path = os.pathsep.join(filter(None, [str(root / "src"), os.environ.get("PYTHONPATH")]))
    (spec / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "caption-curation (current interpreter)",
                "language": "python",
                "env": {"PYTHONPATH": python_path, "CAPTION_CURATION_ROOT": str(root)},
            }
        )
    )
    paths = os.environ.get("JUPYTER_PATH", "").split(os.pathsep)
    if str(directory) not in paths:
        os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [str(directory), *paths]))
    return name


class NotebookError(RuntimeError):
    """A stage notebook stopped; the message names the original cause (nbclient's cleanup hides it
    behind an ``AssertionError`` with an empty message when the kernel died)."""

    def __init__(self, summary: str, record: dict) -> None:
        super().__init__(summary)
        self.record = record


def root_cause(error: BaseException) -> BaseException:
    """The error that explains a failed notebook run: a dead kernel, a failed cell
    anywhere in the exception chain, else the first error with a message, else ``error``."""
    from nbclient.exceptions import CellExecutionError, DeadKernelError

    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    known = (DeadKernelError, CellExecutionError)
    return next(
        (e for e in chain if isinstance(e, known)),
        next((e for e in chain if str(e).strip()), error),
    )


def running_cell(notebook: NotebookNode) -> int | None:
    """Index of the cell that started but never got its reply (the one the kernel died in)."""
    for index, cell in enumerate(notebook.cells):
        timing = cell.get("metadata", {}).get("execution", {})
        started = "iopub.execute_input" in timing and "shell.execute_reply" not in timing
        if cell.cell_type == "code" and started:
            return index
    return None


def describe_failure(notebook: NotebookNode, error: BaseException) -> dict:
    """The original cause, the cell it happened in and the cgroup memory counters."""
    cause = root_cause(error)
    cell = running_cell(notebook)
    record = {
        "error_type": type(cause).__name__,
        "error": (
            f"{cause.ename}: {cause.evalue}" if hasattr(cause, "ename") else str(cause).strip()
        )[:2000],
        "raised_as": f"{type(error).__name__}: {error}",
        "cell_index": cell,
        "cell_source": notebook.cells[cell].source.splitlines()[0][:200]
        if cell is not None and notebook.cells[cell].source
        else None,
        "cgroup": memory.cgroup_report(),
    }
    if hasattr(cause, "ename"):
        record["cell_error"] = record["error"]
    return record


def mark_failure(notebook: NotebookNode, record: dict) -> None:
    """A markdown cell after the failing cell (or at the end) saying how the run stopped."""
    import nbformat

    events = (record["cgroup"] or {}).get("memory.events", {})
    lines = [
        "## Execution stopped",
        "",
        f"`{record['error_type']}`: {record['error'] or '(no message)'}",
    ]
    if record["error_type"] == "DeadKernelError":
        lines.append(
            "The kernel died while this cell ran (out of memory or a crash in native code); "
            "the cells after it did not run."
        )
    if record["cell_index"] is not None:
        lines.append(f"Cell {record['cell_index']}: `{record['cell_source']}`")
    if events:
        lines.append("cgroup memory.events: " + ", ".join(f"{k}={v}" for k, v in events.items()))
    cell = nbformat.v4.new_markdown_cell("\n".join(lines))
    cell.metadata["tags"] = ["execution-failure"]
    position = len(notebook.cells) if record["cell_index"] is None else record["cell_index"] + 1
    notebook.cells.insert(position, cell)


def run_notebook(ctx: RunContext, *, client_class: type[NotebookClient] | None = None) -> Path:
    """Execute the stage notebook with injected parameters; the executed copy is a stage record
    (``NotebookError`` after saving it when a cell fails)."""
    import nbformat

    if client_class is None:
        from nbclient import NotebookClient

        client_class = NotebookClient

    source = ctx.root / "notebooks" / f"{stage_spec(ctx.stage).notebook}.ipynb"
    notebook = nbformat.read(source, as_version=4)
    parameters = {"CONFIG": ctx.config.path, "METHOD": ctx.method, "RESUME": ctx.resume}
    lines = [
        "# Injected by caption_curation.run",
        *(f"{key} = {value!r}" for key, value in parameters.items()),
    ]
    injected = nbformat.v4.new_code_cell(
        "\n".join(lines), metadata={"tags": ["injected-parameters"]}
    )
    position = next(
        (
            index + 1
            for index, cell in enumerate(notebook.cells)
            if "parameters" in cell.get("metadata", {}).get("tags", [])
        ),
        0,
    )
    notebook.cells.insert(position, injected)
    ctx.output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    target = ctx.output / "notebooks" / f"{source.stem}-{stamp}.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    kernel = kernel_spec(ctx.root / "data/interim/jupyter", ctx.root)
    client = client_class(
        notebook,
        timeout=None,  # a training cell runs for 45 minutes: no cell time-out
        kernel_name=kernel,
        resources={"metadata": {"path": str(ctx.root)}},
    )
    failure = None
    try:
        client.execute()
    except Exception as error:
        record = describe_failure(notebook, error)
        mark_failure(notebook, record)
        failure = NotebookError(f"{record['error_type']}: {record['error']}", record)
        failure.__cause__ = error
    finally:
        nbformat.write(notebook, target)
    if failure is not None:
        ctx.append_invocation(
            {"event": "notebook_failed", "notebook": target.name, **failure.record}
        )
        logger.error("Notebook failed (%s); executed copy saved at %s", failure, target)
        raise failure
    logger.info("Executed notebook saved at %s", target)
    return target
