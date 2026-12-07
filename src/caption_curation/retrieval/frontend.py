"""The SynC front end's files and the candidate graph read from them.

``prefix/`` holds the Top-50 retrieval both ways (``TOP50_ARRAYS``), the Top-K forward candidates
(``forward_indices.npy``) and their round-trip scores (``edge_scores.npy``). ``retrieval_prefix``
writes them (stage 02, and stage 04 on the union pool); ``candidate_graph`` reads the graph back.
Importing this module loads no Torch: the retrieval itself (``retrieval.sync``) is imported when
it is needed.

While it runs, ``prefix/retrieval/`` holds the resumable working files: the running forward Top-50
arrays, the reverse state and, when the retrieval is done, ``retrieval.npz`` with all four Top-50
arrays, which ``prefix/`` then holds a second time. Once every prefix file is complete the working
files are removed (about 55 % of a COCO-size front end), ``retrieval/cursor.json`` (the fallback
counts and timing) stays, and a rerun of a complete prefix reads the scores back without touching
the retrieval (and without removing anything).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import SyncConfig
from ..data.feature_store import RowArray
from ..utils.integrity import require
from ..utils.io import read_json, save_npy

FORWARD_INDICES, EDGE_SCORES = "forward_indices.npy", "edge_scores.npy"
# Front-end files of the stage-02 ``prefix/`` directory: the Top-50 retrieval both ways (file stem
# -> field of ``retrieval.sync.Retrieval``), the Top-K forward candidates, their round-trip scores.
TOP50_ARRAYS = {
    "forward_top50_indices": "forward_indices",
    "forward_top50_similarities": "forward_scores",
    "reverse_top50_indices": "reverse_indices",
    "reverse_top50_similarities": "reverse_scores",
}
# Resumable working files of ``prefix/retrieval`` that the finished prefix duplicates.
WORKING_FILES = ("forward_indices.npy", "forward_scores.npy", "retrieval.npz")


def retrieval_prefix(
    siglip_text: RowArray,
    siglip_image: RowArray,
    sbert_text: RowArray,
    prefix: Path,
    sync: SyncConfig,
    *,
    device: str,
) -> np.ndarray:
    """Top-50 retrieval both ways, the Top-K candidates and their round-trip scores, computed on
    ``device`` and written to ``prefix``; returns the scores. Files that already exist (a resumed
    stage) are kept as written."""
    names = [FORWARD_INDICES, EDGE_SCORES, *(f"{name}.npy" for name in TOP50_ARRAYS)]
    if _prefix_complete(prefix, names):  # nothing is removed here: a finished prefix is read only
        return np.load(prefix / EDGE_SCORES, mmap_mode="r", allow_pickle=False)
    # imported here: the retrieval needs torch, the pairing library does not
    from ..retrieval.sync import bidirectional_top50, roundtrip_scores

    retrieval = bidirectional_top50(
        siglip_text, siglip_image, prefix / "retrieval", sync, device=device
    )
    k, r = sync.forward_k, sync.reverse_k
    scores = roundtrip_scores(
        sbert_text,
        retrieval.forward_indices[:, :k],
        retrieval.reverse_indices[:, :r],
        prefix,
        sync,
        device=device,
    )
    arrays = {
        "forward_indices": retrieval.forward_indices[:, :k],
        **{name: getattr(retrieval, field) for name, field in TOP50_ARRAYS.items()},
    }
    for name, values in arrays.items():
        if not (prefix / f"{name}.npy").is_file():
            save_npy(prefix / f"{name}.npy", np.ascontiguousarray(values))
    require(
        (prefix / EDGE_SCORES).is_file() and len(scores) == len(siglip_text),
        "Round-trip scores are incomplete",
        repair="Rerun the stage with --resume",
    )
    del retrieval
    _drop_working_files(prefix / "retrieval")
    return scores


def _prefix_complete(prefix: Path, names: list[str]) -> bool:
    """Every prefix file exists and the round-trip scores cover every caption (their cursor)."""
    if not all((prefix / name).is_file() for name in names):
        return False
    cursor = prefix / "edge_scores.cursor.json"
    candidates = np.load(prefix / FORWARD_INDICES, mmap_mode="r", allow_pickle=False)
    return cursor.is_file() and int(read_json(cursor).get("rows", 0)) == len(candidates)


def _drop_working_files(directory: Path) -> None:
    """Remove the resumable working files that the complete prefix duplicates (see above)."""
    for name in WORKING_FILES:
        (directory / name).unlink(missing_ok=True)
    for stale in directory.glob("reverse-state-*.npz"):
        stale.unlink()


def candidate_graph(prefix: Path, forward_k: int) -> tuple[np.ndarray, np.ndarray]:
    """The Top-K candidate images of every caption and their round-trip scores."""
    candidates = np.load(prefix / FORWARD_INDICES)
    scores = np.load(prefix / EDGE_SCORES)
    require(
        candidates.shape == scores.shape and candidates.shape[1] == forward_k,
        "Candidates and round-trip scores disagree with sync.forward_k",
        repair="Recompute the prefix",
    )
    return candidates, scores
