"""The known third-party console noise is silenced; other warnings and errors are not."""

from __future__ import annotations

import logging
import os
import warnings

import pytest

from caption_curation.utils import event_log


@pytest.fixture
def restored(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    root = logging.getLogger()
    before = list(root.filters)
    levels = {name: logging.getLogger(name).level for name in event_log.THIRD_PARTY_LOGGERS}
    with warnings.catch_warnings():
        yield
    root.filters[:] = before
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def test_known_warnings_and_root_info_lines_are_dropped_but_real_ones_stay(restored, caplog):
    event_log.quiet_third_party()
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn(
            "`torch_dtype` is deprecated and will be removed", FutureWarning, stacklevel=2
        )
        warnings.warn(
            "Dynamo detected a call to a `functools.lru_cache`-wrapped function",
            UserWarning,
            stacklevel=2,
        )
        warnings.warn("IProgress not found. Please update jupyter", UserWarning, stacklevel=2)
        warnings.warn("a real problem", UserWarning, stacklevel=2)
    assert [str(w.message) for w in caught] == ["a real problem"]
    root = logging.getLogger()
    info = logging.LogRecord("root", logging.INFO, "f", 1, "Loaded model config", None, None)
    warning = logging.LogRecord("root", logging.WARNING, "f", 1, "check this", None, None)
    child = logging.LogRecord("caption_curation.x", logging.INFO, "f", 1, "kept", None, None)
    assert not root.filter(info) and root.filter(warning) and root.filter(child)
    assert logging.getLogger("open_clip").level == logging.WARNING
    event_log.quiet_third_party()  # idempotent
    assert sum(isinstance(f, event_log._DropRootInfo) for f in root.filters) == 1
