"""The selection analysis of the pairing stage (``stages/pairing_analysis.py``) over the 200-caption
fixture: the main arm's set is served again from stages 02 and 03, and what the analysis writes."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from caption_curation import registry
from caption_curation.context import RunContext
from caption_curation.data.tables import CaptionTable
from caption_curation.selection import analysis
from caption_curation.stages import pairing as pairing_stage
from caption_curation.stages import pairing_analysis, pairing_inputs, pairing_render_set
from caption_curation.stages.pairing_inputs import Inputs
from caption_curation.utils.integrity import IntegrityError, WarningLog, int64_sha256
from caption_curation.utils.io import load_npz, read_json, read_jsonl, save_npz, write_json
from fakes.stage_inputs import CAPTIONS, PRIORITY_KNOBS, context, finish, inputs, priority_texts

GAIN_FILE = "metrics/render_gain.npz"


def with_texts(texts: list[str]) -> Inputs:
    """The fixture's inputs over the given caption texts."""
    given = inputs()
    return dataclasses.replace(given, captions=CaptionTable(given.captions.ids, texts))


def with_words() -> Inputs:
    """The fixture's inputs over captions of two and seven words (``priority_texts``)."""
    return with_texts(priority_texts())


def benchmark_style_texts() -> list[str]:
    """Captions of two to seven words, about half of them ending in the " ." of the benchmark
    captions (a word of ``len(text.split())``), so that the word count decides who is longest and
    a count without the final " ." would order the captions differently."""
    rng = np.random.default_rng(8)
    counts = rng.integers(2, 8, CAPTIONS)
    ends = rng.random(CAPTIONS) < 0.5
    return [
        " ".join(f"w{row}x{word}" for word in range(count)) + (" ." if end else "")
        for row, (count, end) in enumerate(zip(counts, ends, strict=True))
    ]


@pytest.fixture
def full_arm(priority: RunContext) -> RunContext:
    """The arm that renders every caption, with the render gain its stage wrote and the ranking
    products of stage 03 the analysis reads."""
    arm = context(priority.root, "repair_all", **PRIORITY_KNOBS)
    rng = np.random.default_rng(3)
    ranking = priority.stage_directory("selection") / "ranking"
    predicted, score = rng.normal(0.01, 0.03, CAPTIONS), rng.random(CAPTIONS)  # by caption row
    np.save(ranking / "predicted_gain.npy", predicted)
    np.save(ranking / "score.npy", score)
    rows = pairing_render_set.render_set(
        arm, registry.method_spec(arm.method).pairing.selection, priority_texts()
    ).rows
    gain = rng.normal(0.01, 0.03, CAPTIONS).astype(np.float32)
    fit_sd = rng.normal(0.17, 0.02, CAPTIONS).astype(np.float32)
    fit_render = rng.normal(0.18, 0.02, CAPTIONS).astype(np.float32)
    save_npz(
        arm.stage_directory("pairing", arm.method) / GAIN_FILE,
        caption_row=rows,
        fit_sd=fit_sd[rows],
        fit_render=fit_render[rows],
        gain=gain[rows],
    )
    # the four products, distinct, for the assertions
    arm.gain, arm.fit_sd, arm.fit_render = gain, fit_sd, fit_render
    arm.predicted, arm.score = predicted, score
    return arm


def test_the_analysis_measures_the_main_recipes_set_against_the_gain_of_every_caption(
    full_arm: RunContext,
) -> None:
    summary = pairing_analysis.selection_analysis(full_arm, with_words())
    main = registry.main_selection()
    expected = pairing_render_set.render_set(
        full_arm, main, priority_texts()
    ).rows  # the main arm's set
    gain = full_arm.gain.astype(np.float64)
    repair = summary["orderings"]["repair"]
    assert repair["captions"] == len(expected) == int(CAPTIONS * main.share)
    assert repair["captured_pct"] == pytest.approx(100 * gain[expected].sum() / gain.sum())
    assert repair["mean_gain"] == pytest.approx(gain[expected].mean())
    assert summary["budget"] == {"share": main.share, "renders": len(expected)}
    assert summary["pilot_captions"] == 10 and summary["captions"] == CAPTIONS
    # the learned order of stage 03 (the identity reversed in this fixture) is the rank_sum set
    learned = np.arange(CAPTIONS)[::-1][: len(expected)]
    assert summary["orderings"]["rank_sum"]["mean_gain"] == pytest.approx(gain[learned].mean())
    # the groups served from random orders differ from draw to draw (and from the learned order's)
    groups = summary["orderings"]["priority_groups_random"]
    assert groups["captured_pct_min"] < groups["captured_pct"] < groups["captured_pct_max"]
    assert groups["captured_pct"] != repair["captured_pct"]


def test_the_random_row_is_the_set_the_random_selection_arms_own_stage_04_writes(
    full_arm: RunContext,
) -> None:
    """Served by the function stage 04 serves it with, under the arm's registered recipe: the set
    the arm's stage 04 would write, not a draw of the analysis."""
    summary = pairing_analysis.selection_analysis(full_arm, with_words())
    arm = context(full_arm.root, registry.RANDOM_METHOD, **PRIORITY_KNOBS)
    stage_rows = pairing_render_set.render_set(
        arm, pairing_inputs.recipe_of(arm).selection, priority_texts()
    ).rows
    assert len(stage_rows) == int(CAPTIONS * registry.random_selection().share)
    gain = full_arm.gain.astype(np.float64)
    main = pairing_render_set.render_set(full_arm, registry.main_selection(), priority_texts()).rows
    record = summary["orderings"]["random_arm"]
    assert record["captions"] == len(stage_rows)
    assert record["captured_pct"] == pytest.approx(100 * gain[stage_rows].sum() / gain.sum())
    assert record["mean_gain"] == pytest.approx(gain[stage_rows].mean())
    assert record["share_positive"] == pytest.approx((gain[stage_rows] > 0).mean())
    assert record["overlap_with_repair"] == pytest.approx(np.isin(stage_rows, main).mean())
    assert set(stage_rows) != set(main)  # a seeded uniform set is not the groups
    # the seed is the random arm's: another [selection] random_seed is another set
    other = context(full_arm.root, registry.RANDOM_METHOD, random_seed=99, **PRIORITY_KNOBS)
    other_rows = pairing_render_set.render_set(other, registry.random_selection(), priority_texts())
    assert set(other_rows.rows) != set(stage_rows)


def test_the_analysis_writes_its_three_files_once_and_reads_them_back(
    full_arm: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = pairing_analysis.selection_analysis(full_arm, with_words())
    metrics = full_arm.stage_directory("pairing", full_arm.method) / "metrics"
    assert read_json(metrics / "selection_analysis.json") == first
    curve = pd.read_csv(metrics / "captured_curve.csv")
    assert set(curve.ordering) == {*analysis.CURVES, *analysis.SETS}
    assert len(curve) == len(analysis.CURVES) * 101 + len(analysis.SETS)
    histogram = pd.read_csv(metrics / "gain_hist.csv")
    assert histogram[histogram.set == "all"].captions.sum() == CAPTIONS
    assert histogram[histogram.set == "selected"].captions.sum() == first["budget"]["renders"]
    monkeypatch.setattr(analysis, "analyse", None)  # a finished analysis is not computed again
    monkeypatch.setattr(pairing_analysis, "analyse", None)
    assert pairing_analysis.selection_analysis(full_arm, with_words()) == first


def test_each_ordering_reads_the_stage_product_it_is_named_after(full_arm: RunContext) -> None:
    """The predicted gain is stage 03's ``predicted_gain.npy``, the rank sum its ``score.npy``, the
    lowest fit is ``render_gain.npz [fit_sd]`` (not ``fit_render``) and the longest is the most
    words of ``len(text.split())``, the final " ." counted: four distinct products, so a stage that
    hands one for another gives another set, and the Spearman of the rank sum is that of
    ``score.npy``."""
    texts = benchmark_style_texts()
    summary = pairing_analysis.selection_analysis(full_arm, with_texts(texts))
    gain = full_arm.gain.astype(np.float64)
    budget = int(CAPTIONS * registry.main_selection().share)
    pilot = pairing_render_set.stage_pilot(full_arm)
    outside = np.setdiff1d(np.arange(CAPTIONS), pilot)
    words = np.asarray([len(text.split()) for text in texts], dtype=np.float64)
    ties = np.random.default_rng(analysis.ANALYSIS_SEED).random(CAPTIONS)  # as the analysis breaks
    intended = {  # the score each ordering sorts by, largest first
        "predicted": full_arm.predicted,
        "lowest_sd_fit": -full_arm.fit_sd.astype(np.float64),
        "longest": words,
    }
    other_products = {  # what a stage that mixed the products up would sort by
        "predicted": full_arm.score,
        "lowest_sd_fit": -full_arm.fit_render.astype(np.float64),
        "longest": np.asarray([len(text.split()) - text.endswith(" .") for text in texts], float),
    }

    def head(score: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        if noise is None:
            return np.argsort(-score, kind="stable")[:budget]
        return np.lexsort((noise, -score))[:budget]

    for name, score in intended.items():
        noise = ties if name == "longest" else None
        record = summary["orderings"][name]
        assert record["mean_gain"] == pytest.approx(gain[head(score, noise)].mean()), name
        # the premise: this is not the set the other product would have given
        wrong = head(other_products[name], noise)
        assert set(wrong) != set(head(score, noise)), name
        assert record["spearman_out_of_pilot"] == pytest.approx(
            spearmanr(score[outside], gain[outside]).statistic
        ), name
    rank_sum = summary["orderings"]["rank_sum"]["spearman_out_of_pilot"]
    assert rank_sum == pytest.approx(spearmanr(full_arm.score[outside], gain[outside]).statistic)
    assert rank_sum != pytest.approx(
        spearmanr(full_arm.predicted[outside], gain[outside]).statistic
    )


def test_a_render_gain_that_does_not_list_every_caption_row_once_is_refused(
    full_arm: RunContext,
) -> None:
    path = full_arm.stage_directory("pairing", full_arm.method) / GAIN_FILE
    given = load_npz(path)

    def refuse(match: str, **changes: np.ndarray) -> None:
        save_npz(path, **{**given, **changes})
        with pytest.raises(IntegrityError, match=match) as error:
            pairing_analysis.selection_analysis(full_arm, with_words())
        assert "render_gain.npz" in str(error.value)  # the error names the file

    rows = given["caption_row"].copy()
    rows[1] = rows[0]  # one row twice, another never
    refuse("exactly once", caption_row=rows)
    rows[1] = CAPTIONS + 3  # a row the source does not have
    refuse("exactly once", caption_row=rows)
    refuse("not a number", gain=np.where(np.arange(CAPTIONS) == 4, np.nan, given["gain"]))
    save_npz(path, **given)
    assert pairing_analysis.selection_analysis(full_arm, with_words())["captions"] == CAPTIONS


def test_the_record_names_the_set_and_the_order_it_measured(full_arm: RunContext) -> None:
    summary = pairing_analysis.selection_analysis(full_arm, with_words())
    main = pairing_render_set.render_set(full_arm, registry.main_selection(), priority_texts())
    assert summary["repair_sha256"] == int64_sha256(main.rows)
    assert summary["order_sha256"] == int64_sha256(np.arange(CAPTIONS)[::-1])
    assert summary["order_sha256"] == main.record["priority"]["order_sha256"]


def main_arm_stage_04(arm: RunContext, *, rows_sha256: str, order_sha256: str) -> None:
    """The stage 04 of the main arm as it stores the identity of its render set and of its order."""
    main = context(arm.root, registry.MAIN_METHOD, **PRIORITY_KNOBS)
    directory = finish(main, "pairing", main.method)
    write_json(directory / "identity.json", {"render_rows_sha256": rows_sha256})
    write_json(directory / "summary.json", {"pool": {"priority": {"order_sha256": order_sha256}}})


def warnings_of(tmp_path, analyse) -> list[dict]:
    """The warnings ``analyse()`` writes to a run's ``warnings.jsonl``."""
    path = tmp_path / "warnings.jsonl"
    WarningLog.bind(path)
    try:
        analyse()
    finally:
        WarningLog.bind(None)
    return list(read_jsonl(path)) if path.is_file() else []


def test_the_analysis_is_compared_with_the_main_arms_stage_04_when_it_exists(
    full_arm: RunContext, tmp_path
) -> None:
    def analyse() -> None:
        metrics = full_arm.stage_directory("pairing", full_arm.method) / "metrics"
        for stale in metrics.glob("selection_analysis.json"):
            stale.unlink()
        pairing_analysis.selection_analysis(full_arm, with_words())

    assert warnings_of(tmp_path / "none", analyse) == []  # the main arm's stage 04 does not exist
    main = pairing_render_set.render_set(full_arm, registry.main_selection(), priority_texts())
    stored = {
        "rows_sha256": int64_sha256(main.rows),
        "order_sha256": main.record["priority"]["order_sha256"],
    }
    main_arm_stage_04(full_arm, **stored)
    assert warnings_of(tmp_path / "same", analyse) == []  # the set and the order it stored
    for field, other in (("rows_sha256", "repair_sha256"), ("order_sha256", "order_sha256")):
        main_arm_stage_04(full_arm, **{**stored, field: "0" * 64})
        [record] = warnings_of(tmp_path / field, analyse)
        assert record["kind"] == "selection_analysis" and record["field"] == other
        assert record["expected"] == "0" * 64 and record["actual"] == stored[field]
    main_arm_stage_04(full_arm, rows_sha256="1" * 64, order_sha256="2" * 64)
    assert len(warnings_of(tmp_path / "both", analyse)) == 2


@pytest.mark.parametrize("stale", ["seed", "draws", "orderings"])
def test_a_stored_analysis_made_with_other_draws_seed_or_orderings_is_measured_again(
    full_arm: RunContext, monkeypatch: pytest.MonkeyPatch, stale: str
) -> None:
    first = pairing_analysis.selection_analysis(full_arm, with_words())
    path = full_arm.stage_directory("pairing", full_arm.method) / "metrics/selection_analysis.json"
    record = read_json(path)
    if stale == "orderings":
        record["orderings"] = {k: v for k, v in record["orderings"].items() if k != "random_arm"}
    else:
        record[stale] += 1
    write_json(path, record)
    calls: list[int] = []
    real = pairing_analysis.analyse
    monkeypatch.setattr(pairing_analysis, "analyse", lambda given: calls.append(1) or real(given))
    assert pairing_analysis.selection_analysis(full_arm, with_words()) == first
    assert calls == [1] and read_json(path) == first  # measured again, and the file is current
    pairing_analysis.selection_analysis(full_arm, with_words())
    assert calls == [1]  # a current record is read back, not measured


def test_only_the_arm_that_renders_every_caption_with_the_ranking_writes_it() -> None:
    wanted = [
        spec.name
        for spec in registry.METHODS
        if spec.pairing is not None
        and spec.pairing.selection.needs_selection
        and spec.pairing.selection.renders_every_caption
    ]
    assert wanted == ["repair_all"]
    assert pairing_stage.selection_analysis is pairing_analysis.selection_analysis


def test_an_arm_that_does_not_render_every_caption_is_refused(priority: RunContext) -> None:
    from caption_curation.utils.integrity import IntegrityError

    arm = context(priority.root, "repair", **PRIORITY_KNOBS)
    save_npz(
        arm.stage_directory("pairing", arm.method) / "metrics/render_gain.npz",
        caption_row=np.arange(80),
        fit_sd=np.zeros(80, np.float32),
        fit_render=np.zeros(80, np.float32),
        gain=np.zeros(80, np.float32),
    )
    with pytest.raises(IntegrityError, match="covers 80 of 200"):
        pairing_analysis.selection_analysis(arm, with_words())
