"""How much of the render gain a render set captures: the analysis of the selection.

The arm that renders every caption knows the gain of a render over the pool picture for every
caption (``gain = fit_render - fit_sd``, the label of the stage-03 pilot). With it, the main arm's
render set and the orderings that could have chosen one are measured against the same total: the
share of the summed gain a set of the registered budget captures (a share of the *signed* total, so
it can exceed 100; null when the total is not positive, as it has no meaning then), its mean gain
and the share of its captions that gain at all. The orderings are registered here, in
``ORDERINGS``:

``oracle``                 the true gain, largest first (the bound no selector reaches)
``predicted``              the ridge's predicted gain of stage 03
``rank_sum``               the learned order of stage 03 (the sum of three ranks)
``lowest_sd_fit``          the lowest SigLIP2 cosine between the caption and its pool picture
``longest``                the most words (ties in a seeded random order)
``priority_groups_random`` the main recipe's groups served from a random order: how much the groups
                           alone capture, ``DRAWS`` draws
``random_draws``           a uniform random order, the same draws (the mean of the registered
                           draws: the curve of the figure)
``random_arm``             the set the random-selection arm renders (a seeded uniform set of the
                           registered budget, the arm that is trained and tested)
``repair``                 the set the main recipe renders

``oracle`` to ``longest`` and ``random_draws`` are orders of every caption, so they have a curve
over the budgets 0 to 100 percent (``captured_curve``); ``priority_groups_random``, ``random_arm``
and ``repair`` are sets of the registered budget and have that one point. The statistics of the
draws are their mean (the record) with their minimum and maximum. A captured share that the table
and the curve both give is one computation: one cumulative sum per order serves the registered
budget and every percent. ``spearman_out_of_pilot`` is the rank correlation of the score an
ordering sorts by with the true gain over the captions the predictor was not fitted on; it and the
predictor's R2 are null where they are undefined (a constant score, a constant gain). The record
carries the identity of what it measured (``repair_sha256``, ``order_sha256``). Pure functions of
arrays: no file, no run directory.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from ..data.pairs import kept_count
from ..utils.integrity import int64_sha256

ORDERINGS = (
    "oracle",
    "predicted",
    "rank_sum",
    "lowest_sd_fit",
    "longest",
    "priority_groups_random",
    "random_draws",
    "random_arm",
    "repair",
)
CURVES = ("oracle", "predicted", "rank_sum", "lowest_sd_fit", "longest", "random_draws")
SETS = ("priority_groups_random", "random_arm", "repair")  # one point, at the registered budget
# The random orderings are ``DRAWS`` uniform permutations: draw ``d`` is the permutation of
# ``default_rng((ANALYSIS_SEED, d))``, so a draw does not depend on how many are made. The seed is
# the stage seed of this analysis (not a training seed, and not the pilot's 7, the rank ties' 9, the
# random arm's 11 or the audit panel's 4101); the ties of ``longest`` take its stream too.
ANALYSIS_SEED = 4301
DRAWS = 20
# The gain histogram's bins are this wide, aligned at 0 (cosine differences, so the width needs no
# scale of the source).
GAIN_BIN_WIDTH = 0.005
BUDGETS_PCT = np.arange(101)  # the budgets of the curves, percent of the captions


@dataclass(frozen=True)
class GainInputs:
    """What the analysis measures, one array per caption of the source (``N`` captions)."""

    gain: np.ndarray  # [N]: SigLIP2 cosine to the render minus cosine to the pool picture
    fit_sd: np.ndarray  # [N]: cosine between the caption and its pool picture
    predicted: np.ndarray  # [N]: the ridge's predicted gain (stage 03)
    score: np.ndarray  # [N]: the rank-sum score (stage 03)
    order: np.ndarray  # [N] int64: the learned order, a permutation of the caption rows
    words: np.ndarray  # [N] int64: whitespace-separated words of every caption
    pilot: np.ndarray  # [P] int64: the pilot's caption rows (the predictor was fitted on them)
    share: float  # the registered budget: the main recipe's share of the captions
    repair: np.ndarray  # [kept_count(N, share)] int64: the main recipe's render set
    random_arm: np.ndarray  # [kept_count(N, share)] int64: the random-selection arm's render set
    # the main recipe's render set served from another order of the captions
    groups: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SelectionAnalysis:
    summary: dict  # selection_analysis.json
    curve: list[dict]  # captured_curve.csv
    histogram: list[dict]  # gain_hist.csv


def _statistics(gain: np.ndarray, rows: np.ndarray, repair: np.ndarray) -> dict:
    """The mean gain of the set ``rows``, the share of its captions that gain and the share of
    them the main recipe also renders."""
    chosen = gain[rows]
    return {
        "mean_gain": float(chosen.mean()),
        "share_positive": float((chosen > 0).mean()),
        "overlap_with_repair": float(repair[rows].mean()),
    }


def _set_captured_pct(gain: np.ndarray, rows: np.ndarray, total: float) -> float:
    """The share of the summed gain the set ``rows`` captures (NaN when ``total`` is not
    positive)."""
    return 100.0 * float(gain[rows].sum()) / total if total > 0 else float("nan")


def _over_draws(draws: list[dict]) -> dict:
    """The mean of every statistic over the draws (the record), with its minimum and maximum."""
    result: dict = {}
    for name in draws[0]:
        values = np.asarray([draw[name] for draw in draws])
        result[name] = float(values.mean())
        result[f"{name}_min"], result[f"{name}_max"] = float(values.min()), float(values.max())
    return result


def _spearman(score: np.ndarray, gain: np.ndarray) -> float | None:
    """The rank correlation of ``score`` with ``gain``; None when there are fewer than two captions
    or either is constant (a source whose captions all have as many words has no rank correlation
    of its word count)."""
    if len(score) < 2:
        return None
    ranks, gain_ranks = rankdata(score), rankdata(gain)
    if ranks.std() == 0.0 or gain_ranks.std() == 0.0:
        return None
    return float(np.corrcoef(ranks, gain_ranks)[0, 1])


def _percent_count(num_captions: int, percent: int) -> int:
    """The captions in ``percent`` percent of ``num_captions``: integer arithmetic, no float
    product to floor."""
    return num_captions * int(percent) // 100


def _captured_pct(gain: np.ndarray, orders: np.ndarray, counts: list[int], total: float):
    """``[len(orders), len(counts)]``: the percent of the summed gain the first ``counts[k]``
    captions of each order capture (NaN when ``total`` is not positive). One cumulative sum per
    order serves every count, so the registered budget and a percent of the curve that is the
    same count are the same number."""
    sums = np.cumsum(gain[orders], axis=1)  # [orders, N]
    captured = np.concatenate([np.zeros((len(orders), 1)), sums], axis=1)[:, counts]
    return captured / total * 100.0 if total > 0 else np.full(captured.shape, np.nan)


def _over_draw_columns(captured: np.ndarray) -> dict[str, np.ndarray]:
    """``[draws, counts]`` captured shares to their mean, minimum and maximum over the draws."""
    return {
        "captured_pct": captured.mean(0),
        "captured_pct_min": captured.min(0),
        "captured_pct_max": captured.max(0),
    }


def _null_for_nan(value):
    """``value`` with every NaN replaced by None (a JSON record has no NaN)."""
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _null_for_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_for_nan(item) for item in value]
    return value


def gain_histogram(gain: np.ndarray, selected: np.ndarray) -> list[dict]:
    """Captions per gain bin (``GAIN_BIN_WIDTH`` wide, aligned at 0), for all captions and for the
    ``selected`` rows, over the bins the gain of all captions reaches."""
    index = np.floor(gain / GAIN_BIN_WIDTH).astype(np.int64)
    first = int(index.min())
    everyone = np.bincount(index - first)
    chosen = np.bincount(index[selected] - first, minlength=len(everyone))
    return [
        {
            "set": name,
            "bin_low": round((first + position) * GAIN_BIN_WIDTH, 10),
            "bin_high": round((first + position + 1) * GAIN_BIN_WIDTH, 10),
            "captions": int(captions),
        }
        for name, counts in (("all", everyone), ("selected", chosen))
        for position, captions in enumerate(counts)
    ]


def is_current(summary: dict) -> bool:
    """Whether a stored ``selection_analysis.json`` was made with the registered draws, seed and
    orderings of this module (a record of other ones is measured again, not read)."""
    return (
        summary.get("seed") == ANALYSIS_SEED
        and summary.get("draws") == DRAWS
        and tuple(summary.get("orderings", ())) == ORDERINGS
    )


def analyse(inputs: GainInputs) -> SelectionAnalysis:
    """The captured gain of every registered ordering at the registered budget (and of the orders
    over budgets 0 to 100 percent in steps of 1), the predictor's quality outside the pilot and
    the gain histogram of all captions and of the main recipe's set. The random orderings are
    ``DRAWS`` draws from ``ANALYSIS_SEED`` (module constants, read when called)."""
    draws, seed = DRAWS, ANALYSIS_SEED
    gain = np.asarray(inputs.gain, dtype=np.float64)
    count = len(gain)
    total = float(gain.sum())
    budget = kept_count(count, inputs.share)
    repair = np.zeros(count, dtype=bool)
    repair[inputs.repair] = True
    scores = {  # the score an ordering sorts by, largest first
        "predicted": np.asarray(inputs.predicted, dtype=np.float64),
        "rank_sum": np.asarray(inputs.score, dtype=np.float64),
        "lowest_sd_fit": -np.asarray(inputs.fit_sd, dtype=np.float64),
        "longest": np.asarray(inputs.words, dtype=np.float64),
    }
    ties = np.random.default_rng(seed).random(count)
    orders = {
        "oracle": np.argsort(-gain, kind="stable"),
        "predicted": np.argsort(-scores["predicted"], kind="stable"),
        "rank_sum": np.asarray(inputs.order),
        "lowest_sd_fit": np.argsort(-scores["lowest_sd_fit"], kind="stable"),
        "longest": np.lexsort((ties, -scores["longest"])),
    }
    permutations = np.stack(
        [np.random.default_rng((seed, draw)).permutation(count) for draw in range(draws)]
    )
    # the captured shares of the orders at the counts of the curve and, last, at the budget
    counts = [*(_percent_count(count, percent) for percent in BUDGETS_PCT), budget]
    captured = {
        name: _captured_pct(gain, order[None], counts, total)[0] for name, order in orders.items()
    }
    random_columns = _over_draw_columns(_captured_pct(gain, permutations, counts, total))
    orderings = {
        name: {
            "captions": budget,
            "captured_pct": float(captured[name][-1]),
            **_statistics(gain, order[:budget], repair),
        }
        for name, order in orders.items()
    }
    orderings["random_draws"] = {
        "captions": budget,
        "draws": draws,
        **{name: float(column[-1]) for name, column in random_columns.items()},
        **_over_draws([_statistics(gain, order[:budget], repair) for order in permutations]),
    }
    group_draws = [
        {
            "captured_pct": _set_captured_pct(gain, rows, total),
            **_statistics(gain, rows, repair),
        }
        for rows in (inputs.groups(order) for order in permutations)
    ]
    orderings["priority_groups_random"] = {
        "captions": budget,
        "draws": draws,
        **_over_draws(group_draws),
    }
    for name, rows in (("random_arm", inputs.random_arm), ("repair", inputs.repair)):
        orderings[name] = {
            "captions": len(rows),
            "captured_pct": _set_captured_pct(gain, rows, total),
            **_statistics(gain, rows, repair),
        }
    outside = np.setdiff1d(np.arange(count), inputs.pilot)  # the captions the predictor never saw
    seen = gain[outside]
    for name, score in scores.items():
        orderings[name]["spearman_out_of_pilot"] = _spearman(score[outside], seen)
    residual = float(((seen - scores["predicted"][outside]) ** 2).sum())
    spread = float(((seen - seen.mean()) ** 2).sum()) if len(seen) else 0.0
    summary = {
        "captions": count,
        "pilot_captions": len(inputs.pilot),
        "budget": {"share": inputs.share, "renders": budget},
        "draws": draws,
        "seed": seed,
        "repair_sha256": int64_sha256(inputs.repair),
        "order_sha256": int64_sha256(inputs.order),
        "gain": {
            "total": total,
            "mean": float(gain.mean()),
            "median": float(np.median(gain)),
            "share_positive": float((gain > 0).mean()),
        },
        "orderings": {name: orderings[name] for name in ORDERINGS},
        "out_of_pilot": {
            "captions": len(outside),
            "r2_predicted": 1.0 - residual / spread if spread > 0 else None,
        },
    }
    columns = {name: {"captured_pct": values} for name, values in captured.items()}
    columns["random_draws"] = random_columns
    curve = [
        {
            "ordering": name,
            "budget_pct": float(percent),
            **{field: float(values[position]) for field, values in columns[name].items()},
        }
        for name in CURVES
        for position, percent in enumerate(BUDGETS_PCT)
    ]
    for name in SETS:  # sets: one point, at the registered budget
        record = orderings[name]
        point = {key: value for key, value in record.items() if key.startswith("captured_pct")}
        curve.append({"ordering": name, "budget_pct": 100.0 * inputs.share, **point})
    return SelectionAnalysis(
        _null_for_nan(summary), _null_for_nan(curve), gain_histogram(gain, inputs.repair)
    )
