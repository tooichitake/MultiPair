"""The SynC front end files and the candidate graph read from them (``retrieval.frontend``): what a
finished front end leaves on disk (its working files are removed) and that a complete prefix is
read back without retrieving again."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import SyncConfig
from caption_curation.retrieval import frontend
from caption_curation.utils.integrity import IntegrityError

POOL, K = 60, 5  # a pool larger than the caption count; the forward candidates per caption


def graph(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    candidates = np.stack([rng.choice(POOL, size=K, replace=False) for _ in range(40)])
    return candidates, np.round(rng.uniform(0.6, 1.0, size=(40, K)), 1)


def test_the_candidate_graph_must_have_forward_k_columns(tmp_path: Path) -> None:
    candidates, scores = graph()
    np.save(tmp_path / frontend.FORWARD_INDICES, candidates)
    np.save(tmp_path / frontend.EDGE_SCORES, scores)
    loaded = frontend.candidate_graph(tmp_path, K)
    np.testing.assert_array_equal(loaded[0], candidates)
    with pytest.raises(IntegrityError, match="forward_k"):
        frontend.candidate_graph(tmp_path, K + 1)


def unit(rng: np.random.Generator, rows: int, width: int) -> np.ndarray:
    values = rng.standard_normal((rows, width))
    return (values / np.linalg.norm(values, axis=1, keepdims=True)).astype(np.float32)


def inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    return unit(rng, 70, 16), unit(rng, POOL, 16), unit(rng, 70, 12)


def config() -> SyncConfig:
    return SyncConfig()


def prefix_of(text, images, sbert, directory: Path) -> np.ndarray:
    """``retrieval_prefix`` on the CPU."""
    return frontend.retrieval_prefix(text, images, sbert, directory, config(), device="cpu")


def listing(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


def test_a_finished_front_end_removes_the_working_files_its_arrays_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, images, sbert = inputs()
    kept = tmp_path / "kept"
    with monkeypatch.context() as patch:  # a run that keeps the working files
        patch.setattr(frontend, "_drop_working_files", lambda directory: None)
        prefix_of(text, images, sbert, kept)
    assert {"retrieval.npz", "forward_indices.npy", "forward_scores.npy"} <= listing(
        kept / "retrieval"
    )

    prefix = tmp_path / "prefix"
    scores = prefix_of(text, images, sbert, prefix)
    expected = {"cursor.json", "forward_indices.cursor.json", "forward_scores.cursor.json"}
    assert listing(prefix / "retrieval") == expected
    for name in (
        "forward_top50_indices",
        "forward_top50_similarities",
        "reverse_top50_indices",
        "reverse_top50_similarities",
        "forward_indices",
        "edge_scores",
    ):  # the arrays are those of the run that kept its working files
        np.testing.assert_array_equal(
            np.load(prefix / f"{name}.npy"), np.load(kept / f"{name}.npy")
        )
    candidates, edge = frontend.candidate_graph(prefix, config().forward_k)
    assert len(candidates) == len(edge) == len(scores) == 70
    assert candidates.shape == (70, config().forward_k)

    # dropping the working files of the run that kept them leaves what the other run left
    (kept / "retrieval" / "reverse-state-0.npz").write_bytes(b"")
    frontend._drop_working_files(kept / "retrieval")
    assert listing(kept / "retrieval") == expected


def test_a_complete_prefix_is_read_back_without_a_new_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, images, sbert = inputs()
    prefix = tmp_path / "prefix"
    scores = np.array(prefix_of(text, images, sbert, prefix))

    def refuse(*args, **kwargs):
        raise AssertionError("the retrieval ran again")

    monkeypatch.setattr("caption_curation.retrieval.sync.bidirectional_top50", refuse)
    again = prefix_of(text, images, sbert, prefix)
    np.testing.assert_array_equal(np.asarray(again), scores)
