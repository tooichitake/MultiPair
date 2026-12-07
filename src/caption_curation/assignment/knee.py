"""The registered Kneedle rule and the exact search for the reuse weight w.

For the weights the search visits the flow is solved on the training captions only. Two data-level
quantities are recorded: x = mean score loss of a caption against its own best candidate, and
y = effective number of images exp(H) of the image-use distribution. Both are min-max normalized
over the interval ends and the selected w maximizes y - x (Kneedle; ties take the smaller w). No
validation, test, judge or human signal is used. The maximum over the continuous interval is
found by ``exact_knee``.

Pure functions of arrays and of an ``evaluate`` callable; nothing here reads or writes a
directory (the record of a search is ``assignment.weight_record``). The image pool is only a
count: ``image_count`` may exceed the number of captions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..metrics.reuse import reuse_statistics
from .flow import COST_SCALE, RANK_TIE_BREAK

KNEE_X, KNEE_Y = "mean_loss_vs_own_best", "effective_images"
# The weight search: the criterion is normalized by the flows at the two ends of the interval, and
# the exact root search stops when the bracket is 0.1 % wide or after 16 solves, end points
# included (it gives 0.0749 for COCO, 0.0983 for CC3M and 0.0895 for SS1M).
WEIGHT_INTERVAL = (0.0, 1.0)
WEIGHT_SEARCH_TOLERANCE = 1e-3  # relative width of the final bracket
WEIGHT_SEARCH_MAX_SOLVES = 16


SOLVER_FIELDS = (
    "solve_seconds",
    "build_seconds",
    "maximum_quantization_error",
    "objective",
    "pair_cost",
    "reuse_term",
)


def flow_settings() -> dict:
    """The settings every flow and weight search runs with, for the identity of a stage product
    that depends on them."""
    return {
        "weight_interval": list(WEIGHT_INTERVAL),
        "weight_search_tolerance": WEIGHT_SEARCH_TOLERANCE,
        "weight_search_max_solves": WEIGHT_SEARCH_MAX_SOLVES,
        "rank_tie_break": RANK_TIE_BREAK,
        "flow_cost_scale": COST_SCALE,
    }


def assignment_statistics(
    image_rows: np.ndarray, scores: np.ndarray, best_scores: np.ndarray, image_count: int
) -> dict:
    """Image use (``metrics.reuse.reuse_statistics``) and score loss of a hard assignment
    over every caption, with the reuse histogram as {"pairs per image": images}."""
    reuse = reuse_statistics(image_rows, num_images=image_count)
    loss = best_scores - scores
    return {
        **reuse.summary(),
        "reuse_histogram": reuse.histogram_dict(),
        "mean_score": float(scores.mean()),
        KNEE_X: float(loss.mean()),
        "share_not_on_best": float((loss > 0).mean()),
    }


@dataclass(frozen=True)
class TradeoffPoint:
    weight: float
    statistics: dict


def min_max(values: np.ndarray) -> np.ndarray:
    """``values`` scaled to [0, 1] by their range (all zero when they are all equal)."""
    span = values.max() - values.min()
    return np.zeros_like(values) if span == 0 else (values - values.min()) / span


def kneedle(points: Sequence[TradeoffPoint]) -> tuple[int, list[float]]:
    """Index of the selected point and the normalized y - x score of every point."""
    x = np.asarray([point.statistics[KNEE_X] for point in points], dtype=np.float64)
    y = np.asarray([point.statistics[KNEE_Y] for point in points], dtype=np.float64)
    scores = min_max(y) - min_max(x)
    return int(np.argmax(scores)), scores.tolist()


def exact_knee(
    evaluate: Callable[[float], TradeoffPoint],
    lower: float,
    upper: float,
    *,
    tolerance: float = WEIGHT_SEARCH_TOLERANCE,
    max_solves: int = WEIGHT_SEARCH_MAX_SOLVES,
) -> list[TradeoffPoint]:
    """The weight that maximizes the registered Kneedle criterion over the continuous interval.

    The criterion is the one of ``kneedle`` with its normalization taken at the interval's ends
    (the grid's smallest and largest weight): J(w) = (y - y0) / (y1 - y0) - (x - x0) / (x1 - x0).
    For the convex flow, d(mean loss) = w * d(ln y) exactly (the optimum satisfies d(pair cost) +
    w * d(reuse term) = 0 and ln y = ln n - reuse term / n), so dJ/dw = y' * (1 / (y1 - y0) - w /
    (y * (x1 - x0))) and J has its maximum where w / y(w) = (x1 - x0) / (y1 - y0), the only sign
    change of that factor when w / y(w) increases. The root is found by the Illinois form of
    regula falsi on the evaluated points; no flow is solved twice, so the search costs two end
    points plus a handful of solves, and every solved point is returned (sorted by weight) for
    the trade-off table. The selected point is the best J among them (``kneedle`` on the result),
    which is a solved weight, so its pairs exist. ``evaluate`` may cache (a resumed run).
    The exact weight differs from the one a grid of 0, .01, ... 1 would give (w-analysis: COCO
    0.0749, CC3M 0.0983, SS1M 0.0895 against the grid's 0.075, 0.1, 0.1).
    """
    low, high = evaluate(float(lower)), evaluate(float(upper))
    points = [low, high]
    dx = high.statistics[KNEE_X] - low.statistics[KNEE_X]
    dy = high.statistics[KNEE_Y] - low.statistics[KNEE_Y]
    if dx <= 0 or dy <= 0:  # no trade-off: ``kneedle`` takes the smaller weight
        return sorted(points, key=lambda point: point.weight)
    target = dx / dy

    def gap(point: TradeoffPoint) -> float:
        return point.weight / point.statistics[KNEE_Y] - target

    a, b, fa, fb = low.weight, high.weight, gap(low), gap(high)
    if fa >= 0 or fb <= 0:  # the maximum is at an end of the interval
        return sorted(points, key=lambda point: point.weight)
    side = 0
    while len(points) < max_solves and b - a > tolerance * b:
        weight = float(f"{(a * fb - b * fa) / (fb - fa):.6g}")
        if not a < weight < b:
            weight = float(f"{(a + b) / 2:.6g}")
            if not a < weight < b:
                break
        point = evaluate(weight)
        points.append(point)
        value = gap(point)
        if value == 0:
            break
        if value < 0:
            a, fa = weight, value
            if side == -1:
                fb /= 2
            side = -1
        else:
            b, fb = weight, value
            if side == 1:
                fa /= 2
            side = 1
    return sorted(points, key=lambda point: point.weight)
