"""The on-disk record of a weight search and the search on a candidate graph.

``search_weight`` runs the exact knee search (``assignment.knee``) on any flow that returns a
trade-off point per weight (``MaskedFlow.solve_point``), and ``knee_search`` adds the flow at the
selected weight, with or without a ``tradeoff/`` directory: ``w_<weight>/{pairs.npz,
statistics.json}`` for every solved weight, ``selection.json`` and (written by the stage from
``plot_arguments``) ``tradeoff.png``.

Library code of stage 02 and 04: every function takes explicit directories and arrays, never a
run context or a configuration.

A recorded search is resumed only on the graph it was made on: every ``statistics.json`` carries
the ``fingerprint`` of the graph and the flow settings (``graph_fingerprint``), and a directory
whose fingerprint differs (a stale ``tradeoff/`` of another graph once gave one graph the weight
of another) stops the search with a repair hint instead of being read back.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from ..data.pairs import Pairs
from ..utils.integrity import require
from ..utils.io import read_json, write_json
from .flow import COST_SCALE, RANK_TIE_BREAK, FlowResult
from .knee import KNEE_X, KNEE_Y, WEIGHT_INTERVAL, TradeoffPoint, exact_knee, kneedle


def weight_dir(tradeoff: Path, weight: float) -> Path:
    return tradeoff / f"w_{weight:g}"


def graph_fingerprint(*arrays: np.ndarray, **settings: float | int | str | None) -> str:
    """SHA-256 of a flow's graph and settings: the dtype, shape and bytes of every array (the
    candidates, the scores, the mask of allowed arcs, in a fixed order) and the settings (image
    count, tie break, cost scale, exit price). Two flows with the same fingerprint have the same
    weights, so a recorded search can be read back for one and only for one."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(array.data)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return digest.hexdigest()


def problem_fingerprint(candidates: np.ndarray, scores: np.ndarray, image_count: int) -> str:
    """The fingerprint of the stage-02 flow (every candidate allowed, no exit) over this graph."""
    return graph_fingerprint(
        np.asarray(candidates, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
        image_count=image_count,
        rank_tie_break=RANK_TIE_BREAK,
        cost_scale=COST_SCALE,
    )


def record_point(
    tradeoff: Path, point: TradeoffPoint, result: FlowResult, fingerprint: str
) -> None:
    """``w_<weight>/pairs.npz`` and ``statistics.json`` of one solved weight, with the graph's
    fingerprint."""
    directory = weight_dir(tradeoff, point.weight)
    Pairs.from_assignment(result.image_rows, result.ranks, result.scores).save(
        directory / "pairs.npz"
    )
    write_json(
        directory / "statistics.json",
        {
            "weight": point.weight,
            **point.statistics,
            "diagnostics": result.diagnostics,
            "fingerprint": fingerprint,
        },
    )


SolvePoint = Callable[[float], tuple[TradeoffPoint, FlowResult]]


def search_weight(
    solve: SolvePoint,
    tradeoff: Path | None = None,
    *,
    fingerprint: str | None = None,
) -> list[TradeoffPoint]:
    """The solved points of the exact knee search (``exact_knee``) on any flow, sorted by
    weight: ``solve(w)`` returns the trade-off point of weight ``w`` and its flow
    (``MaskedFlow.solve_point``). With ``tradeoff`` every solved weight is
    recorded with the ``fingerprint`` of the graph (``graph_fingerprint``, required then) and a
    point whose ``statistics.json`` exists is read back (a resumed search visits the same weights
    again) only when it carries the same fingerprint; without ``tradeoff`` nothing is written."""
    require(
        tradeoff is None or fingerprint,
        "A recorded weight search needs the fingerprint of its graph",
        repair="Pass fingerprint=graph_fingerprint(...) (problem_fingerprint(candidates, scores, "
        "image_count) for the stage-02 flow)",
    )

    def evaluate(weight: float) -> TradeoffPoint:
        if tradeoff is not None:
            path = weight_dir(tradeoff, weight) / "statistics.json"
            if path.is_file():
                statistics = read_json(path)
                require(
                    statistics.get("fingerprint") == fingerprint,
                    f"{path} was recorded on another graph or flow setting",
                    repair=f"Delete {tradeoff} (a stale weight search) and rerun the stage",
                )
                return TradeoffPoint(float(weight), statistics)
        point, result = solve(weight)
        if tradeoff is not None:
            record_point(tradeoff, point, result, fingerprint)
        return point

    return exact_knee(evaluate, *WEIGHT_INTERVAL)


def select_weight(points: list[TradeoffPoint], tradeoff: Path) -> float:
    """The Kneedle weight: writes ``selection.json`` (the figure is ``plot_arguments``)."""
    index, knee_scores = kneedle(points)
    knee = points[index].weight
    write_json(
        tradeoff / "selection.json",
        {
            "rule": "Kneedle: x = mean score loss vs own best, y = effective images, both min-max "
            "normalized at the ends of the weight interval; argmax y - x (ties: smaller w); the "
            "continuous maximum by root search (exact_knee), selected among the solved "
            "points",
            "solved_weights": [point.weight for point in points],
            "chosen_weight": knee,
            "points": [
                {
                    "weight": point.weight,
                    "knee_score": score,
                    KNEE_Y: point.statistics[KNEE_Y],
                    KNEE_X: point.statistics[KNEE_X],
                    "max_reuse": point.statistics["max_reuse"],
                }
                for point, score in zip(points, knee_scores, strict=True)
            ],
        },
    )
    return knee


def plot_arguments(points: list[TradeoffPoint]) -> dict:
    """The keyword arguments of ``viz.curation.plot_weight_tradeoff`` for the solved points."""
    index, knee_scores = kneedle(points)
    return {
        "weights": [point.weight for point in points],
        "score_loss": [point.statistics[KNEE_X] for point in points],
        "effective_images": [point.statistics[KNEE_Y] for point in points],
        "knee_weight": points[index].weight,
        "knee_scores": knee_scores,
        "unused_share": [
            1 - point.statistics["unique_images"] / point.statistics["pool_images"]
            for point in points
        ],
    }


class WeightedFlow(Protocol):
    """A flow that solves any reuse weight (``MaskedFlow``)."""

    def solve(self, weight: float) -> FlowResult: ...

    def solve_point(self, weight: float) -> tuple[TradeoffPoint, FlowResult]: ...


def knee_search(
    flow: WeightedFlow,
    tradeoff: Path | None = None,
    *,
    fingerprint: str | None = None,
) -> tuple[list[TradeoffPoint], float, FlowResult]:
    """The solved points of ``search_weight``, the Kneedle weight and the flow at that weight.

    The flow is the search's own solve of that weight (the results of the search, about eight
    ``FlowResult`` of three ``[captions]`` arrays each, stay in memory); it is solved once more
    only when a resumed search read that point back from ``tradeoff``."""
    results: dict[float, FlowResult] = {}

    def solve(weight: float) -> tuple[TradeoffPoint, FlowResult]:
        point, result = flow.solve_point(weight)
        results[point.weight] = result
        return point, result

    points = search_weight(solve, tradeoff, fingerprint=fingerprint)
    knee = points[kneedle(points)[0]].weight
    return points, knee, results[knee] if knee in results else flow.solve(knee)
