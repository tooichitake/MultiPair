"""Console and per-invocation log file setup."""

from __future__ import annotations

import logging
from pathlib import Path

from caption_curation.utils.event_log import EventLog, setup_logging
from caption_curation.utils.io import read_jsonl
from fakes.paths import files_under


def test_console_line_once_after_basic_config_and_one_log_file_per_invocation(
    tmp_path, monkeypatch, capsys
):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.WARNING)
    logging.basicConfig(level=logging.INFO)  # what ``run.py --engine python`` does first
    setup_logging(tmp_path / "a.log")
    logging.getLogger("x").info("first")
    setup_logging(tmp_path / "b.log")
    setup_logging(tmp_path / "b.log")  # idempotent
    logging.getLogger("x").info("second")
    for handler in root.handlers:
        handler.flush()
    err = capsys.readouterr().err
    assert err.count("first") == 1 and err.count("second") == 1
    assert (tmp_path / "a.log").read_text().count("first") == 1
    assert "second" not in (tmp_path / "a.log").read_text()
    assert "first" not in (tmp_path / "b.log").read_text()
    assert (tmp_path / "b.log").read_text().count("second") == 1
    for handler in root.handlers:
        handler.close()


def test_an_event_log_creates_its_directory_with_the_first_write(tmp_path: Path) -> None:
    path = tmp_path / "stage" / "logs" / "events.jsonl"
    log = EventLog(path)
    log.close()  # nothing recorded, nothing written
    assert files_under(tmp_path) == []
    log.append({"row": 1})
    log.close()
    assert list(read_jsonl(path)) == [{"row": 1}]
