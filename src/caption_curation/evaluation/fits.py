"""The complete fits of one arm as stage 06 reads them: the record of a fit (``job.json`` of stage
05) and the window rows its readings are chosen from.

Stage 06 never loads a weights file. The two the fit kept (the best window on the source's own
benchmark and the last) are named in ``best`` and ``last`` for the record; the readings come from
the stored predictions of the windows the selection rule chooses (``evaluation.selection``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FitRecord:
    """A complete fit (``job.json`` of stage 05)."""

    method: str
    captioner: str
    seed: int
    directory: Path
    windows: list[dict]  # window, step and the CIDEr of every domain of every window
    best: dict  # the window kept on the source's own benchmark: window, step, CIDEr, path, sha256
    last: dict  # the last window, the same keys
    pairs: int
    train_seconds: float
    protocol_sha256: str | None  # the protocol record the fit was trained under (None: smoke)
    benchmarks: list[str]  # the benchmarks every window decoded, the source's own first
    own_benchmark: str  # the one whose CIDEr chose the weights the fit kept as its best

    @property
    def window_count(self) -> int:
        return len(self.windows)

    @classmethod
    def from_job(cls, job: Mapping[str, Any], directory: Path) -> FitRecord:
        return cls(
            job["method"],
            job["captioner"],
            int(job["seed"]),
            directory,
            job["windows"],
            job["best"],
            job["last"],
            job["pairs"],
            job["train_seconds"],
            job["protocol_sha256"],
            list(job["benchmarks"]),
            job["own_benchmark"],
        )


Fits = dict[int, FitRecord]  # seed -> fit
