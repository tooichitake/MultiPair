"""Which window of a fit is its reading: the rule that chooses it, in one place.

Per fit (one seed) and per benchmark, the window with the highest CIDEr on that benchmark's
evaluated split; a tie takes the earliest window; NoCaps is chosen by its overall CIDEr and its
in, near and out-of-domain subsets are read at that window. Every other metric of a benchmark is
read at the window chosen by its CIDEr. The mean over the seeds of the per-seed values is the
number a table reports. No validation split takes part in the choice and the choice never reaches
back into training: a fit trains the same whatever its windows score.

The rows are the window rows of ``job.json`` (``training.windows.window_row``): ``window``,
``step`` and ``CIDEr``, the CIDEr of every domain of the window by domain name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..utils.integrity import require

SELECTION_METRIC = "CIDEr"
# The rule as one sentence: ``selection.json`` of stage 06 and the protocol record carry it.
RULE = (
    "Per fit and per benchmark, the window with the highest CIDEr on the benchmark's evaluated "
    "split (the earliest of equal windows), with the benchmark's subsets and every other metric "
    "read at that window, and the mean over the seeds of the per-seed values as the number a "
    "table reports."
)


@dataclass(frozen=True)
class WindowChoice:
    window: int  # 1-based
    step: int
    CIDEr: float


def choose_window(rows: Sequence[Mapping], benchmark: str) -> WindowChoice:
    """The window of ``rows`` (the fit's window rows) with the highest CIDEr on ``benchmark``; the
    earliest of equal ones."""
    require(bool(rows), "A fit without windows has no chosen window", repair="Train the fit")
    best = rows[0]
    for row in rows[1:]:
        if row[SELECTION_METRIC][benchmark] > best[SELECTION_METRIC][benchmark]:
            best = row
    return WindowChoice(int(best["window"]), int(best["step"]), best[SELECTION_METRIC][benchmark])


def choose_all(rows: Sequence[Mapping], benchmarks: Iterable[str]) -> dict[str, WindowChoice]:
    """The chosen window of every benchmark, in the order of ``benchmarks``."""
    return {benchmark: choose_window(rows, benchmark) for benchmark in benchmarks}
