"""A dead kernel or a failed cell is recorded with its original cause, not nbclient's cleanup."""

from __future__ import annotations

from types import SimpleNamespace

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError, DeadKernelError

from caption_curation.notebook_runner import NotebookError, root_cause, run_notebook
from caption_curation.utils.event_log import EventLog
from caption_curation.utils.io import read_jsonl


def make_context(tmp_path):
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# title"),
            nbformat.v4.new_code_cell("CONFIG = None", metadata={"tags": ["parameters"]}),
            nbformat.v4.new_code_cell("first()"),
            nbformat.v4.new_code_cell("crash()"),
            nbformat.v4.new_code_cell("never()"),
        ]
    )
    (tmp_path / "notebooks").mkdir()
    nbformat.write(notebook, tmp_path / "notebooks" / "01_prepare.ipynb")
    output = tmp_path / "out"

    def append_invocation(record):
        log = EventLog(output / "invocations.jsonl", max_records=1)
        log.append(record)
        log.close()

    return SimpleNamespace(
        append_invocation=append_invocation,
        root=tmp_path,
        stage="prepare",
        method=None,
        resume=False,
        config=SimpleNamespace(path="configs/x.toml"),
        output=output,
    )


def start(cell, *, reply: bool) -> None:
    cell.metadata["execution"] = {"iopub.execute_input": "t"}
    if reply:
        cell.metadata["execution"]["shell.execute_reply"] = "t"


class DyingClient:
    """Runs until the cell ``crash()``, where the kernel dies and the cleanup raises a bare
    AssertionError (what nbclient does)."""

    def __init__(self, notebook, **_):
        self.notebook = notebook

    def execute(self):
        for cell in self.notebook.cells:
            if cell.cell_type != "code":
                continue
            start(cell, reply="crash" not in cell.source)
            if "crash" in cell.source:
                try:
                    raise DeadKernelError("Kernel died")
                except DeadKernelError:
                    raise AssertionError from None


class FailingCellClient:
    def __init__(self, notebook, **_):
        self.notebook = notebook

    def execute(self):
        start(self.notebook.cells[3], reply=True)
        raise CellExecutionError("traceback text", "ValueError", "bad value")


@pytest.fixture(autouse=True)
def jupyter_path(monkeypatch, tmp_path):
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path / "jupyter"))


def test_a_dead_kernel_is_named_in_the_record_and_the_saved_notebook(tmp_path):
    ctx = make_context(tmp_path)
    with pytest.raises(NotebookError, match="DeadKernelError: Kernel died") as raised:
        run_notebook(ctx, client_class=DyingClient)
    assert raised.value.record["cell_source"] == "crash()"
    saved = nbformat.read(next((ctx.output / "notebooks").glob("*.ipynb")), as_version=4)
    markers = [c for c in saved.cells if "execution-failure" in c.metadata.get("tags", [])]
    assert len(markers) == 1 and "DeadKernelError" in markers[0].source
    # The explanation sits right after the cell that was running, before the cells that never ran.
    index = saved.cells.index(markers[0])
    assert saved.cells[index - 1].source == "crash()" and saved.cells[index + 1].source == "never()"
    records = list(read_jsonl(ctx.output / "invocations.jsonl"))
    assert records[-1]["event"] == "notebook_failed"
    assert records[-1]["error_type"] == "DeadKernelError" and "cgroup" in records[-1]


def test_a_failed_cell_keeps_its_exception_name(tmp_path):
    ctx = make_context(tmp_path)
    with pytest.raises(NotebookError, match="ValueError") as raised:
        run_notebook(ctx, client_class=FailingCellClient)
    assert raised.value.record["cell_error"] == "ValueError: bad value"


def test_root_cause_prefers_the_known_error_over_an_empty_message():
    try:
        try:
            raise DeadKernelError("Kernel died")
        except DeadKernelError:
            raise AssertionError from None
    except AssertionError as error:
        assert isinstance(root_cause(error), DeadKernelError)
    plain = RuntimeError("only this")
    assert root_cause(plain) is plain


class QuietClient:
    def __init__(self, notebook, **_):
        pass

    def execute(self):
        pass


def injected_parameters(directory, stage: str, notebook: str, **fields) -> str:
    directory.mkdir()
    ctx = make_context(directory)
    nbformat.write(
        nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell("CONFIG = None", metadata={"tags": ["parameters"]})]
        ),
        directory / "notebooks" / notebook,
    )
    ctx.stage, ctx.method = stage, "sync"
    vars(ctx).update(fields)
    saved = nbformat.read(run_notebook(ctx, client_class=QuietClient), as_version=4)
    (cell,) = [c for c in saved.cells if "injected-parameters" in c.metadata.get("tags", [])]
    return cell.source


def test_every_notebook_receives_the_config_the_method_and_resume_only(tmp_path):
    for stage, notebook in (
        ("evaluation", "06_evaluation.ipynb"),
        ("training", "05_training.ipynb"),
    ):
        injected = injected_parameters(tmp_path / stage, stage, notebook)
        assert "METHOD = 'sync'" in injected and "RESUME = False" in injected
        assert "UNLOCK" not in injected
