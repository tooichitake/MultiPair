"""The analysis of the selection (``selection.analysis``): how much of the render gain a set and
the registered orderings capture, on arrays small enough to check by hand."""

from __future__ import annotations

import json

import numpy as np
import pytest

from caption_curation.data.pairs import kept_count
from caption_curation.selection import analysis
from caption_curation.selection.analysis import GAIN_BIN_WIDTH, ORDERINGS, GainInputs, analyse
from caption_curation.utils.integrity import int64_sha256

N = 400
SHARE = 0.25  # 100 renders


def inputs(seed: int = 0, **changes) -> GainInputs:
    """A gain that the predictor follows with noise, a score that follows it less, captions of
    1 to 20 words, a pilot of 20 captions, a main set that is the 100 best predicted and a
    random-selection arm's set of 100 uniformly drawn captions."""
    rng = np.random.default_rng(seed)
    gain = rng.normal(0.01, 0.03, N)
    predicted = gain + rng.normal(0, 0.02, N)
    score = gain + rng.normal(0, 0.06, N)
    values = {
        "gain": gain,
        "fit_sd": rng.normal(0.17, 0.03, N) - gain,
        "predicted": predicted,
        "score": score,
        "order": np.argsort(-score, kind="stable"),
        "words": rng.integers(1, 21, size=N),
        "pilot": np.sort(rng.choice(N, 20, replace=False)),
        "share": SHARE,
        "repair": np.argsort(-predicted, kind="stable")[:100],
        "random_arm": rng.permutation(N)[:100],
        "groups": lambda order: order[:100],  # the groups served from an order: its first 100
    }
    return GainInputs(**{**values, **changes})


def analyse_with(monkeypatch: pytest.MonkeyPatch, given, draws: int, seed: int | None = None):
    """``analyse`` with ``draws`` random draws (and, if given, another seed): the constants are the
    module's, so a test sets them for its call."""
    monkeypatch.setattr(analysis, "DRAWS", draws)
    if seed is not None:
        monkeypatch.setattr(analysis, "ANALYSIS_SEED", seed)
    return analyse(given)


def test_every_registered_ordering_is_reported_at_the_budget_with_the_same_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = analyse_with(monkeypatch, inputs(), 5).summary
    assert tuple(summary["orderings"]) == ORDERINGS
    assert summary["budget"] == {"share": SHARE, "renders": 100}
    assert ORDERINGS.index("random_draws") + 1 == ORDERINGS.index("random_arm")
    for name, record in summary["orderings"].items():
        assert record["captions"] == 100, name
        assert {"captured_pct", "mean_gain", "share_positive", "overlap_with_repair"} <= set(record)
    drawn = summary["orderings"]["random_draws"]
    assert drawn["draws"] == 5 and drawn["captured_pct_min"] <= drawn["captured_pct"]
    assert drawn["captured_pct"] <= drawn["captured_pct_max"]
    assert "captured_pct_min" not in summary["orderings"]["oracle"]


def test_captured_gain_is_the_share_of_the_signed_total_and_the_oracle_bounds_every_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = inputs()
    summary = analyse_with(monkeypatch, given, 5).summary
    gain, total = given.gain, given.gain.sum()
    best = np.sort(gain)[::-1][:100]
    assert summary["gain"]["total"] == pytest.approx(total)
    assert summary["orderings"]["oracle"]["captured_pct"] == pytest.approx(100 * best.sum() / total)
    assert summary["orderings"]["oracle"]["share_positive"] == 1.0
    repair = summary["orderings"]["repair"]
    assert repair["captured_pct"] == pytest.approx(100 * gain[given.repair].sum() / total)
    assert repair["mean_gain"] == pytest.approx(gain[given.repair].mean())
    assert repair["overlap_with_repair"] == 1.0
    rank_sum = summary["orderings"]["rank_sum"]  # the learned order of stage 03, as it is
    assert rank_sum["captured_pct"] == pytest.approx(100 * gain[given.order[:100]].sum() / total)
    for record in summary["orderings"].values():
        assert record["captured_pct"] <= summary["orderings"]["oracle"]["captured_pct"] + 1e-9
    # a predictor that follows the gain beats a uniform draw, the draws average the total share
    assert repair["captured_pct"] > summary["orderings"]["random_draws"]["captured_pct"]
    assert summary["orderings"]["random_draws"]["captured_pct"] == pytest.approx(25.0, abs=6.0)
    # the random-selection arm's set is measured as the set it is, not as a draw
    arm = summary["orderings"]["random_arm"]
    assert arm["captured_pct"] == pytest.approx(100 * gain[given.random_arm].sum() / total)
    assert arm["mean_gain"] == pytest.approx(gain[given.random_arm].mean())
    assert arm["share_positive"] == pytest.approx((gain[given.random_arm] > 0).mean())
    on_repair = np.isin(given.random_arm, given.repair).mean()
    assert arm["overlap_with_repair"] == pytest.approx(on_repair)
    assert "draws" not in arm and "captured_pct_min" not in arm


def test_the_spearman_of_each_score_and_the_r2_of_the_predictor_are_taken_outside_the_pilot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = inputs()
    summary = analyse_with(monkeypatch, given, 2).summary
    outside = np.setdiff1d(np.arange(N), given.pilot)
    seen = given.gain[outside]
    expected = {
        "predicted": given.predicted,
        "rank_sum": given.score,
        "lowest_sd_fit": -given.fit_sd,
        "longest": given.words.astype(float),
    }
    for name, score in expected.items():
        reference = np.corrcoef(
            np.argsort(np.argsort(score[outside])), np.argsort(np.argsort(seen))
        )[0, 1]
        if (
            name != "longest"
        ):  # no ties in a continuous score: the ranks are the plain argsort ranks
            assert summary["orderings"][name]["spearman_out_of_pilot"] == pytest.approx(reference)
        assert "spearman_out_of_pilot" in summary["orderings"][name]
    assert "spearman_out_of_pilot" not in summary["orderings"]["oracle"]
    residual = ((seen - given.predicted[outside]) ** 2).sum()
    r2 = 1 - residual / ((seen - seen.mean()) ** 2).sum()
    assert summary["out_of_pilot"] == {"captions": N - 20, "r2_predicted": pytest.approx(r2)}
    assert summary["orderings"]["predicted"]["spearman_out_of_pilot"] > 0.5


def test_the_curves_cover_every_percent_and_the_sets_have_one_point_at_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = analyse_with(monkeypatch, inputs(), 3)
    rows = result.curve
    for name in analysis.CURVES:
        curve = [row for row in rows if row["ordering"] == name]
        assert [row["budget_pct"] for row in curve] == [float(p) for p in range(101)], name
        assert curve[0]["captured_pct"] == 0.0 and curve[100]["captured_pct"] == pytest.approx(
            100.0
        )
    points = {row["ordering"]: row for row in rows if row["ordering"] not in analysis.CURVES}
    assert set(points) == set(analysis.SETS) == {"priority_groups_random", "random_arm", "repair"}
    assert all(row["budget_pct"] == 25.0 for row in points.values())
    at_budget = next(r for r in rows if r["ordering"] == "oracle" and r["budget_pct"] == 25.0)
    oracle = result.summary["orderings"]["oracle"]
    assert at_budget["captured_pct"] == pytest.approx(oracle["captured_pct"], rel=1e-12)
    for name in ("repair", "random_arm"):
        assert points[name]["captured_pct"] == result.summary["orderings"][name]["captured_pct"]
        assert "captured_pct_min" not in points[name]
    assert "captured_pct_min" in points["priority_groups_random"]


def sized_inputs(count: int, share: float, seed: int) -> GainInputs:
    """``count`` captions with a noisy gain and scores, so that two ways of adding the same gains
    differ in the last digit (the fixture of 400 captions is too small to tell them apart)."""
    rng = np.random.default_rng(seed)
    gain = rng.normal(0.01, 0.03, count)
    score = gain + rng.normal(0, 0.05, count)
    order = np.argsort(-score, kind="stable")
    kept = kept_count(count, share)
    return GainInputs(
        gain=gain,
        fit_sd=rng.normal(0.17, 0.03, count),
        predicted=gain + rng.normal(0, 0.02, count),
        score=score,
        order=order,
        words=rng.integers(1, 21, size=count),
        pilot=np.sort(rng.choice(count, 50, replace=False)),
        share=share,
        repair=order[:kept],
        random_arm=rng.permutation(count)[:kept],
        groups=lambda rows: rows[:kept],
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_point_of_the_table_and_of_the_curve_is_one_number(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """The table (selection_analysis.json) and the curve (captured_curve.csv) are read for the
    same point: not equal to a tolerance, equal (one cumulative sum serves both, for an order and
    for the mean, minimum and maximum of the draws)."""
    monkeypatch.setattr(analysis, "DRAWS", 20)
    result = analyse(sized_inputs(3000, 0.2, seed))
    for name in analysis.CURVES:
        record = result.summary["orderings"][name]
        point = next(r for r in result.curve if r["ordering"] == name and r["budget_pct"] == 20.0)
        for field in ("captured_pct", "captured_pct_min", "captured_pct_max"):
            if field in point:
                assert point[field] == record[field], (name, field)
    assert "captured_pct_min" in next(r for r in result.curve if r["ordering"] == "random_draws")


def small_inputs(count: int, share: float) -> GainInputs:
    """``count`` captions whose gain falls from 1.0 in steps of 1/count, every order the same."""
    rows = np.arange(count)
    gain = 1.0 - rows / count
    return GainInputs(
        gain=gain,
        fit_sd=gain,
        predicted=gain,
        score=gain,
        order=rows,
        words=np.ones(count, dtype=np.int64),
        pilot=rows[:2],
        share=share,
        repair=rows[: kept_count(count, share)],
        random_arm=rows[::2][: kept_count(count, share)],
        groups=lambda order: order[: kept_count(count, share)],
    )


def test_a_percent_of_the_curve_is_a_whole_number_of_captions_by_integer_arithmetic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """29 percent of 100 captions is 29: the float product 100 * 0.29 is 28.999999999999996 and
    floors to 28."""
    assert int(100 * 0.29) == 28  # the arithmetic the curve must not use
    assert analysis._percent_count(100, 29) == 29
    assert analysis._percent_count(100_000, 29) == 29_000
    assert analysis._percent_count(542_401, 40) == 216_960
    given = small_inputs(100, 0.25)
    gain = given.gain
    rows = {
        r["budget_pct"]: r
        for r in analyse_with(monkeypatch, given, 2).curve
        if r["ordering"] == "oracle"
    }
    for percent in (7, 29, 57, 58):
        expected = 100 * gain[:percent].sum() / gain.sum()
        assert rows[float(percent)]["captured_pct"] == pytest.approx(expected, rel=1e-12), percent


def test_a_draw_does_not_depend_on_how_many_draws_are_made_and_the_seed_changes_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    few = analyse_with(monkeypatch, inputs(), 2).summary["orderings"]["random_draws"]
    many = analyse_with(monkeypatch, inputs(), 6).summary["orderings"]["random_draws"]
    assert few["captured_pct_min"] >= many["captured_pct_min"] - 1e-12  # draws 0 and 1 are shared
    assert few["captured_pct_max"] <= many["captured_pct_max"] + 1e-12
    again = analyse_with(monkeypatch, inputs(), 2).summary["orderings"]["random_draws"]
    assert again == few
    other = analyse_with(monkeypatch, inputs(), 2, seed=analysis.ANALYSIS_SEED + 1).summary[
        "orderings"
    ]["random_draws"]
    assert other != few


def test_the_record_names_what_it_measured_and_is_current_only_for_the_constants_it_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = inputs()
    summary = analyse_with(monkeypatch, given, 3).summary
    assert summary["repair_sha256"] == int64_sha256(given.repair)
    assert summary["order_sha256"] == int64_sha256(given.order)
    assert summary["repair_sha256"] != summary["order_sha256"]
    assert analysis.is_current(summary)
    assert not analysis.is_current({**summary, "seed": summary["seed"] + 1})
    assert not analysis.is_current({**summary, "draws": summary["draws"] + 1})
    without = {k: v for k, v in summary["orderings"].items() if k != "random_arm"}
    assert not analysis.is_current({**summary, "orderings": without})
    renamed = {("random" if k == "random_draws" else k): v for k, v in summary["orderings"].items()}
    assert not analysis.is_current({**summary, "orderings": renamed})
    assert not analysis.is_current({})


def test_the_histogram_counts_every_caption_in_bins_aligned_at_zero() -> None:
    gain = np.asarray([-0.0125, -0.001, 0.0, 0.004, 0.005, 0.012, 0.0151])
    selected = np.asarray([1, 4])
    rows = analysis.gain_histogram(gain, selected)
    everyone = [row for row in rows if row["set"] == "all"]
    chosen = [row for row in rows if row["set"] == "selected"]
    assert sum(row["captions"] for row in everyone) == len(gain)
    assert sum(row["captions"] for row in chosen) == 2
    assert [(row["bin_low"], row["bin_high"]) for row in everyone][:3] == [
        (-0.015, -0.01),
        (-0.01, -0.005),
        (-0.005, 0.0),
    ]
    assert len(everyone) == len(chosen) and all(
        row["bin_high"] - row["bin_low"] == pytest.approx(GAIN_BIN_WIDTH) for row in rows
    )
    counts = {row["bin_low"]: row["captions"] for row in everyone}
    assert counts[0.0] == 2 and counts[0.005] == 1 and counts[-0.005] == 1  # 0.0 and 0.004; 0.005


def test_a_gain_that_does_not_sum_to_a_positive_total_has_no_captured_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Renders that do not improve the fit on average: a share of the total has no meaning, so the
    captured shares are null, and the rest of the record is the same kind of record."""
    losing = inputs(gain=np.random.default_rng(1).normal(-0.01, 0.03, N))
    result = analyse_with(monkeypatch, losing, 3)
    assert result.summary["gain"]["total"] < 0
    for record in result.summary["orderings"].values():
        assert record["captured_pct"] is None and record["mean_gain"] is not None
    assert all(row["captured_pct"] is None for row in result.curve)
    assert result.summary["orderings"]["random_draws"]["captured_pct_min"] is None
    json.dumps([result.summary, result.curve], allow_nan=False)  # a JSON record: no NaN


def test_the_longest_ordering_takes_the_most_words_first(monkeypatch: pytest.MonkeyPatch) -> None:
    words = np.arange(N) % 20 + 1  # 1 to 20 words, 20 captions of each
    gain = 0.001 * words + np.random.default_rng(2).normal(0, 1e-4, N)  # longer captions gain more
    orderings = analyse_with(monkeypatch, inputs(gain=gain, words=words), 2).summary["orderings"]
    longest = orderings["longest"]
    assert longest["captured_pct"] == pytest.approx(100 * (16 + 17 + 18 + 19 + 20) / 210, abs=0.5)
    assert longest["captured_pct"] > orderings["random_draws"]["captured_pct"] + 15
    assert longest["captured_pct"] <= orderings["oracle"]["captured_pct"] + 1e-9
    assert longest["spearman_out_of_pilot"] > 0.9


def test_the_predicted_and_the_lowest_fit_orderings_take_their_best_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = inputs()  # the main set of this fixture is the 100 best predicted captions
    orderings = analyse_with(monkeypatch, given, 3).summary["orderings"]
    assert orderings["predicted"]["overlap_with_repair"] == 1.0
    assert orderings["predicted"]["captured_pct"] == pytest.approx(
        orderings["repair"]["captured_pct"]
    )
    # the lowest cosine to the pool picture is where the render gains (fit_sd = noise - gain)
    assert (
        orderings["lowest_sd_fit"]["captured_pct"] > orderings["random_draws"]["captured_pct"] + 5
    )


def test_a_constant_score_a_constant_gain_or_a_pilot_of_everything_leave_the_statistics_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = analyse_with(monkeypatch, inputs(words=np.full(N, 7)), 2).summary
    assert summary["orderings"]["longest"]["spearman_out_of_pilot"] is None
    assert summary["orderings"]["predicted"]["spearman_out_of_pilot"] is not None
    flat = analyse_with(monkeypatch, inputs(gain=np.full(N, 0.01)), 2).summary
    assert flat["out_of_pilot"]["r2_predicted"] is None
    assert flat["orderings"]["predicted"]["spearman_out_of_pilot"] is None
    everything = analyse_with(monkeypatch, inputs(pilot=np.arange(N)), 2).summary
    assert everything["out_of_pilot"] == {"captions": 0, "r2_predicted": None}
    assert everything["orderings"]["predicted"]["spearman_out_of_pilot"] is None
    for record in (summary, flat, everything):
        json.dumps(record, allow_nan=False)
