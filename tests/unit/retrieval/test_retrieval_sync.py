"""SynC retrieval on the CPU (exact, returned = persisted arrays) and the encoder cache identity."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.config import SyncConfig
from caption_curation.retrieval import sync
from caption_curation.retrieval.sync import (
    TOPK,
    Retrieval,
    bidirectional_top50,
    roundtrip_scores,
    sync_selection,
)

SETTINGS = SyncConfig()
TILES = {"device": "cpu", "query_chunk_size": 16, "key_chunk_size": 24}


def banks(n: int = 70, m: int = 60, d: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    text = rng.standard_normal((n, d)).astype(np.float32)
    images = rng.standard_normal((m, d)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    images /= np.linalg.norm(images, axis=1, keepdims=True)
    return text, images


def test_top50_is_exact_and_equals_the_persisted_retrieval(tmp_path: Path) -> None:
    text, images = banks()
    retrieval = bidirectional_top50(text, images, tmp_path, SETTINGS, **TILES)
    similarity = text.astype(np.float64) @ images.T.astype(np.float64)
    expected = np.argsort(-similarity, axis=1, kind="stable")[:, :TOPK]
    np.testing.assert_array_equal(retrieval.forward_indices, expected)
    reverse = np.argsort(-similarity.T, axis=1, kind="stable")[:, :TOPK]
    np.testing.assert_array_equal(retrieval.reverse_indices, reverse)
    loaded = Retrieval.load(tmp_path / "retrieval.npz", {})
    for field in ("forward_indices", "forward_scores", "reverse_indices", "reverse_scores"):
        ours, stored = getattr(retrieval, field), getattr(loaded, field)
        assert ours.dtype == stored.dtype
        np.testing.assert_array_equal(ours, stored)
    again = bidirectional_top50(
        text, images, tmp_path, SETTINGS, **TILES
    )  # the finished run is reused
    np.testing.assert_array_equal(again.forward_scores, retrieval.forward_scores)


def test_roundtrip_scores_take_the_best_reverse_reference(tmp_path: Path) -> None:
    text, images = banks()
    retrieval = bidirectional_top50(text, images, tmp_path, SETTINGS, **TILES)
    forward, reverse = retrieval.forward_indices[:, :3], retrieval.reverse_indices[:, :2]
    scores = roundtrip_scores(
        text, forward, reverse, tmp_path, SETTINGS, device="cpu", score_chunk_size=8
    )
    half = text.astype(np.float16)
    references = half[reverse[forward]]  # [captions, 3, 2, d]
    expected = np.einsum("ikrd,id->ikr", references, half).max(axis=2).astype(np.float32)
    np.testing.assert_allclose(np.asarray(scores), expected, atol=2e-3)
    assert len(sync_selection(np.asarray(scores), 0.9).kept_rows) == int(70 * 0.9)


def test_a_kill_between_the_forward_commits_and_the_main_cursor_resumes_exactly(
    tmp_path: Path, monkeypatch
) -> None:
    """The main cursor is committed last and alone says how many rows are done: a kill after the
    forward arrays committed (in any commit, the first included) leaves the result unchanged."""
    from caption_curation.retrieval import sync
    from caption_curation.utils.resume import ResumeCursor

    text, images = banks()
    monkeypatch.setattr(sync, "RETRIEVAL_COMMIT_SECONDS", 0)  # commit after every chunk
    reference = bidirectional_top50(text, images, tmp_path / "reference", SETTINGS, **TILES)
    for crash_at in (1, 3):
        run = tmp_path / f"run{crash_at}"
        original, calls = ResumeCursor.commit, {"n": 0}

        def commit(self, _original=original, _calls=calls, _at=crash_at, **values):
            if self.path.name == "cursor.json" and "reverse_state" in values:
                _calls["n"] += 1
                if _calls["n"] == _at:
                    raise KeyboardInterrupt
            return _original(self, **values)

        with monkeypatch.context() as patch:
            patch.setattr(ResumeCursor, "commit", commit)
            with contextlib.suppress(KeyboardInterrupt):
                bidirectional_top50(text, images, run, SETTINGS, **TILES)
        resumed = bidirectional_top50(text, images, run, SETTINGS, **TILES)
        for field in ("forward_indices", "forward_scores", "reverse_indices", "reverse_scores"):
            np.testing.assert_array_equal(getattr(resumed, field), getattr(reference, field))


class CountingBank:
    """A RowArray-shaped source that counts how often its pages are released."""

    def __init__(self, values: np.ndarray) -> None:
        self.values, self.shape, self.calls = values, values.shape, []

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, key):
        return self.values[key]

    def release(self, *, drop_cache: bool = False) -> None:
        self.calls.append(drop_cache)


def test_device_bank_releases_a_bank_it_has_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync, "UPLOAD_BLOCK_ROWS", 4)
    monkeypatch.setattr(sync, "RELEASE_EVERY_ROWS", 8)
    values = np.arange(40 * 3, dtype=np.float32).reshape(40, 3)
    source = CountingBank(values)
    bank = sync.device_bank(source, device="cpu", dtype="float32")
    torch.testing.assert_close(bank, torch.from_numpy(values))
    assert source.calls[-1] is True and source.calls.count(False) == 4  # rows 8, 16, 24, 32
    plain = sync.device_bank(values, device="cpu", dtype="float32")  # a plain array has no release
    torch.testing.assert_close(plain, bank)
