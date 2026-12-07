"""SynC front end: exact bidirectional Top-50 retrieval, MiniLM round-trip scores and SynC's own
independent selection.

Retrieval shares every caption x image score tile between the two directions (both banks resident
on the GPU, FP32, TF32 off). Top-51 is kept so that rows whose 50th and 51st scores are within
``boundary_tolerance`` are recomputed with the one-query full-key oracle (the upstream kernel),
which keeps the upstream tie order. The round-trip score of caption i and candidate image j is the
maximum FP16 MiniLM dot between caption i and the reverse Top-2 captions of image j. Both kernels
are regression-tested against the recorded COCO front end; results are persisted with a cursor and
a periodic reverse-state snapshot, so an interrupted run resumes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config import SyncConfig
from ..data.feature_store import RowArray
from ..data.pairs import kept_count
from ..utils.integrity import require
from ..utils.io import load_npz, save_npz
from ..utils.resume import ChunkedArrayWriter, ResumeCursor

Features = np.ndarray | RowArray  # a bank of rows in memory or memory-mapped

TOPK = 50
# How the score tiles are cut (speed and memory settings): the queries and keys of the retrieval go
# through the GPU in tiles of QUERY_CHUNK_SIZE x KEY_CHUNK_SIZE, the round-trip scores in blocks of
# SCORE_CHUNK_SIZE captions.
QUERY_CHUNK_SIZE = 2048
KEY_CHUNK_SIZE = 8192
SCORE_CHUNK_SIZE = 1024
UPLOAD_BLOCK_ROWS = 2048  # rows cast on the CPU and copied to the GPU per block
RELEASE_EVERY_ROWS = 131072  # rows between two releases of the source's memory maps (a multiple)
SCORE_COMMIT_CHUNKS = 64  # round-trip score chunks between cursor commits
RETRIEVAL_COMMIT_SECONDS = 300.0  # retrieval cursor commit cadence


def device_bank(
    values: Features, *, device: str, dtype: str, processing_dtype: str | None = None
) -> torch.Tensor:
    """Upload a bank in bounded blocks (cast on the CPU, no full-size host copy).

    ``dtype`` / ``processing_dtype`` name torch dtypes (``"float16"``, ``"float32"``).
    """
    target = getattr(torch, dtype)
    bank = torch.empty(tuple(values.shape), dtype=target, device=device)
    release = getattr(values, "release", None)  # a RowArray over memory maps
    for start in range(0, len(values), UPLOAD_BLOCK_ROWS):
        if release is not None and start and start % RELEASE_EVERY_ROWS == 0:
            release()  # bound the pages this process maps to about RELEASE_EVERY_ROWS rows
        rows = torch.as_tensor(
            np.asarray(values[start : start + UPLOAD_BLOCK_ROWS]),
            dtype=getattr(torch, processing_dtype or dtype),
        )
        require(
            bool(torch.isfinite(rows).all()),
            "Feature rows contain non-finite values",
            repair="Re-encode the features",
        )
        bank[start : start + len(rows)].copy_(rows.to(dtype=target))
    if release is not None:  # the bank is on the device: forget the file's pages too
        values.release(drop_cache=True)
    return bank


def _require_strict_fp32() -> dict:
    require(
        not torch.backends.cuda.matmul.allow_tf32
        and torch.get_float32_matmul_precision() == "highest",
        "Exact retrieval requires TF32 disabled and float32 matmul precision 'highest'",
        repair="Do not enable TF32 outside the PCM-Net training step",
    )
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }


@dataclass(frozen=True)
class Retrieval:
    forward_indices: np.ndarray  # [captions, 50] image rows
    forward_scores: np.ndarray
    reverse_indices: np.ndarray  # [images, 50] caption rows
    reverse_scores: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path: Path, metadata: dict) -> Retrieval:
        arrays = load_npz(path)
        return cls(
            arrays["forward_indices"],
            arrays["forward_scores"],
            arrays["reverse_indices"],
            arrays["reverse_scores"],
            metadata,
        )


class _RetrievalState:
    """Forward Top-50 rows on disk plus the running reverse Top-51 on the GPU, resumable.

    A commit saves the reverse state as ``reverse-state-<rows>.npz``, then the forward arrays, then
    the cursor (which names the state file); the previous state file is removed afterwards.
    """

    def __init__(
        self, directory: Path, captions: int, images: int, width: int, device: str | torch.device
    ) -> None:
        self.directory = directory
        self.forward_indices = ChunkedArrayWriter(
            directory / "forward_indices.npy", (captions, TOPK), np.int64
        )
        self.forward_scores = ChunkedArrayWriter(
            directory / "forward_scores.npy", (captions, TOPK), np.float32
        )
        self.cursor = ResumeCursor(directory / "cursor.json")
        self.reverse_best = torch.full(
            (images, width), -torch.inf, device=device, dtype=torch.float32
        )
        self.reverse_rows = torch.full((images, width), -1, device=device, dtype=torch.long)
        # the main cursor is committed last and names the reverse state: it alone says how many rows
        # are done; forward rows past it (a kill between the commits) are written again
        self.start_row = int(self.cursor.get("rows", 0))
        self.forward_indices.rewind(self.start_row)
        self.forward_scores.rewind(self.start_row)
        if self.start_row:
            state = load_npz(directory / self.cursor.get("reverse_state"))
            self.reverse_best.copy_(torch.as_tensor(state["scores"], device=device))
            self.reverse_rows.copy_(torch.as_tensor(state["indices"], device=device))
        self.fallback_forward = int(self.cursor.get("fallback_forward_rows", 0))

    def write(self, start: int, best: torch.Tensor, selected: torch.Tensor) -> None:
        self.forward_indices.write(start, selected[:, :TOPK].cpu().numpy())
        self.forward_scores.write(start, best[:, :TOPK].cpu().numpy())

    def commit(self, stop: int) -> None:
        name = f"reverse-state-{stop:09d}.npz"
        save_npz(
            self.directory / name,
            scores=self.reverse_best.cpu().numpy(),
            indices=self.reverse_rows.cpu().numpy(),
        )
        self.forward_indices.commit()
        self.forward_scores.commit()
        previous = self.cursor.get("reverse_state", None)
        self.cursor.commit(
            rows=stop, reverse_state=name, fallback_forward_rows=self.fallback_forward
        )
        if previous and previous != name:
            (self.directory / previous).unlink(missing_ok=True)


def _uncertain(scores, tolerance: float):
    """Rows whose consecutive kept scores are within ``tolerance`` (a possible boundary tie)."""
    return ((scores[:, :-1] - scores[:, 1:]).abs() <= tolerance).any(dim=1)


def _query_chunk(query, keys, start: int, state: _RetrievalState, key_chunk: int, width: int):
    """Top-51 of a query chunk over every key tile; the same tiles update the reverse Top-51."""
    device, m = query.device, len(keys)
    best = torch.empty((len(query), 0), device=device)
    selected = torch.empty((len(query), 0), device=device, dtype=torch.long)
    for begin in range(0, m, key_chunk):
        end = min(begin + key_chunk, m)
        tile = query @ keys[begin:end].T
        scores, offsets = torch.topk(tile, min(TOPK + 1, end - begin), dim=1)
        merged = torch.cat((best, scores), dim=1)
        merged_rows = torch.cat((selected, offsets + begin), dim=1)
        best, positions = torch.topk(merged, min(TOPK + 1, merged.shape[1]), dim=1)
        selected = torch.gather(merged_rows, 1, positions)
        scores_r, offsets_r = torch.topk(tile.T, min(width, len(query)), dim=1)
        merged_r = torch.cat((state.reverse_best[begin:end], scores_r), dim=1)
        merged_rows_r = torch.cat((state.reverse_rows[begin:end], offsets_r + start), dim=1)
        values_r, positions_r = torch.topk(merged_r, width, dim=1)
        state.reverse_best[begin:end] = values_r
        state.reverse_rows[begin:end] = torch.gather(merged_rows_r, 1, positions_r)
    return best, selected


def bidirectional_top50(
    text: Features,
    images: Features,
    directory: Path,
    settings: SyncConfig,
    *,
    device: str,
    query_chunk_size: int = QUERY_CHUNK_SIZE,
    key_chunk_size: int = KEY_CHUNK_SIZE,
) -> Retrieval:
    """Exhaustive Top-50 in both directions from shared tiles on ``device``; resumable from
    ``directory``.

    The finished retrieval is also written as ``retrieval.npz`` (a later call loads it).
    """
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "retrieval.npz"
    if done.is_file():
        return Retrieval.load(done, ResumeCursor(directory / "cursor.json").state)
    require(
        text.shape[1] == images.shape[1] and len(text) >= TOPK and len(images) >= TOPK,
        "Retrieval needs matching dimensions and at least 50 captions and images",
        repair="Check the feature arrays",
    )
    backend = _require_strict_fp32()
    n, m = len(text), len(images)
    width = min(TOPK + 1, n)
    state = _RetrievalState(directory, n, m, width, device)
    queries = device_bank(text, device=device, dtype="float32")
    keys = device_bank(images, device=device, dtype="float32")
    tolerance = settings.boundary_tolerance
    last_commit, started = time.monotonic(), time.perf_counter()
    with torch.inference_mode():
        for start in range(state.start_row, n, query_chunk_size):
            stop = min(start + query_chunk_size, n)
            best, selected = _query_chunk(
                queries[start:stop], keys, start, state, key_chunk_size, width
            )
            flagged = torch.nonzero(_uncertain(best, tolerance), as_tuple=False)
            for local in flagged.flatten().cpu().tolist():
                values, indices = torch.topk(queries[start + local][None] @ keys.T, TOPK)
                best[local, :TOPK], selected[local, :TOPK] = values[0], indices[0]
                state.fallback_forward += 1
            state.write(start, best, selected)
            if time.monotonic() - last_commit >= RETRIEVAL_COMMIT_SECONDS or stop == n:
                state.commit(stop)
                last_commit = time.monotonic()
        reverse_best, reverse_rows = state.reverse_best, state.reverse_rows
        flagged_reverse = (
            torch.nonzero(_uncertain(reverse_best, tolerance), as_tuple=False)
            .flatten()
            .cpu()
            .tolist()
        )
        for row in flagged_reverse:
            values, indices = torch.topk(keys[row][None] @ queries.T, TOPK)
            reverse_best[row, :TOPK], reverse_rows[row, :TOPK] = values[0], indices[0]
    metadata = {
        "backend": backend,
        "forward_fallback_rows": state.fallback_forward,
        "reverse_fallback_rows": len(flagged_reverse),
        "boundary_tolerance": tolerance,
        "elapsed_seconds": time.perf_counter() - started,
        "kernel": "shared score tiles; exact Top-50; uncertain rows use the one-query oracle",
    }
    retrieval = Retrieval(  # in memory, as a later call loads it from retrieval.npz
        np.array(state.forward_indices.close()),
        np.array(state.forward_scores.close()),
        reverse_rows[:, :TOPK].cpu().numpy(),
        reverse_best[:, :TOPK].cpu().numpy(),
        metadata,
    )
    save_npz(
        done,
        forward_indices=retrieval.forward_indices,
        forward_scores=retrieval.forward_scores,
        reverse_indices=retrieval.reverse_indices,
        reverse_scores=retrieval.reverse_scores,
    )
    state.cursor.commit(**metadata)
    for stale in directory.glob("reverse-state-*.npz"):
        stale.unlink()
    queries = keys = state = reverse_best = reverse_rows = None  # free the resident banks
    torch.cuda.empty_cache()
    return retrieval


def roundtrip_scores(
    sbert: Features,
    forward: np.ndarray,
    reverse: np.ndarray,
    directory: Path,
    settings: SyncConfig,
    *,
    device: str,
    score_chunk_size: int = SCORE_CHUNK_SIZE,
) -> np.ndarray:
    """Max FP16 MiniLM dot between each caption and the reverse references of each candidate.

    ``forward`` is [captions, K] image rows, ``reverse`` [images, R] caption rows. The bank is
    resident in FP16 (cast from FP32 rows) on ``device``; the reference gather and matmul run in
    chunks of ``score_chunk_size`` captions.
    """
    writer = ChunkedArrayWriter(directory / "edge_scores.npy", forward.shape, np.float32)
    if writer.complete:
        return writer.close()
    bank = device_bank(sbert, device=device, dtype=settings.score_dtype, processing_dtype="float32")
    reverse_gpu = torch.as_tensor(np.asarray(reverse), dtype=torch.long, device=device)
    with torch.inference_mode():
        for start in range(writer.rows_done, len(forward), score_chunk_size):
            stop = min(start + score_chunk_size, len(forward))
            chosen = torch.as_tensor(
                np.asarray(forward[start:stop]), dtype=torch.long, device=device
            )
            references = bank[reverse_gpu[chosen]]
            source = bank[torch.arange(start, stop, device=device)]
            scores = torch.matmul(references, source[:, None, :, None]).squeeze(-1).amax(dim=2)
            writer.write(start, scores.float().cpu().numpy())
            writer.commit_every(SCORE_COMMIT_CHUNKS * score_chunk_size)
    del bank, reverse_gpu
    torch.cuda.empty_cache()
    return writer.close()


@dataclass(frozen=True)
class SyncSelection:
    kept_rows: np.ndarray  # the top floor(keep_share * N) caption rows, ascending


def sync_selection(edge_scores: np.ndarray, keep_share: float) -> SyncSelection:
    """SynC: independent argmax per caption, then keep the global top ``floor(share * N)``.

    ``np.argmax`` takes the first candidate on equal score; the stable sort keeps caption order on
    equal global score; ``int(N * share)`` is the upstream kept count.
    """
    scores = np.asarray(edge_scores)
    require(
        bool(np.isfinite(scores).all()), "Round-trip scores must be finite", repair="Recompute them"
    )
    ranks = np.argmax(scores, axis=1)
    chosen = scores[np.arange(len(scores)), ranks]
    order = np.argsort(-chosen, kind="stable").astype(np.int64)
    count = kept_count(len(scores), keep_share)
    return SyncSelection(np.sort(order[:count]))
