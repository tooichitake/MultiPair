"""The ridge gain regressor: recovers a planted signal, picks its penalty by leave-one-out, and
survives a save and a load."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import SelectionConfig
from caption_curation.selection.features import FeatureTable
from caption_curation.selection.pilot import sample_pilot
from caption_curation.selection.regressor import MODEL_JSON, GainRegressor, _design, r2
from caption_curation.utils.integrity import IntegrityError

N, FEATURES, TEXT = 2_000, 12, 16


def planted(noise: float = 0.01, seed: int = 0, in_text: bool = False):
    """Features and text vectors for N captions. The gain is 0.5 f0 - 0.3 f1 + 0.2 text0 + noise,
    or with ``in_text`` 0.5 text0 - 0.3 text1 + 0.2 text2 + noise (the text block is not
    transformed, so the signal stays exactly linear in the design)."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(N, FEATURES)).astype(np.float32)
    text = rng.normal(size=(N, TEXT)).astype(np.float32)
    if in_text:
        signal = 0.5 * text[:, 0] - 0.3 * text[:, 1] + 0.2 * text[:, 2]
    else:
        signal = 0.5 * values[:, 0] - 0.3 * values[:, 1] + 0.2 * text[:, 0]
    gain = signal + noise * rng.normal(size=N)
    table = FeatureTable(tuple(f"f{i}" for i in range(FEATURES)), values)
    return table, text, gain


def config(**changes) -> SelectionConfig:
    return SelectionConfig(pilot_size=300, chunk_rows=500, **changes)


def test_ridge_recovers_a_planted_linear_signal() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=1)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    prediction = model.predict(table, text)
    held = np.setdiff1d(np.arange(N), pilot)
    assert r2(gain[held], prediction[held]) > 0.9  # the quantile transform costs a few points
    assert model.report.loo_r2 > 0.9 and model.report.pilot_size == 300
    assert model.report.n_columns == FEATURES + TEXT
    # the signal in the text block is found with its weights, the other columns get almost none
    table, text, gain = planted(in_text=True)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    assert r2(gain[held], model.predict(table, text)[held]) > 0.99
    assert np.argsort(-np.abs(model.coef))[:3].tolist() == [FEATURES, FEATURES + 1, FEATURES + 2]


def test_noise_free_data_takes_the_smallest_penalty_and_pure_noise_a_large_one() -> None:
    table, text, gain = planted(noise=0.0, in_text=True)
    pilot = sample_pilot(N, 300, seed=1)
    exact = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    assert exact.report.alpha_index <= 1
    noise = np.random.default_rng(5).normal(size=N)
    useless = GainRegressor.fit(table, text, pilot, noise[pilot], config())
    assert useless.report.alpha_index >= 11
    assert useless.report.loo_r2 < 0.05  # nothing to explain, and the report says so
    with pytest.raises(IntegrityError, match="explains too little"):
        useless.check()
    exact.check()  # a good fit passes the alert threshold


def test_the_penalty_is_the_one_with_the_smallest_leave_one_out_error() -> None:
    """Brute force: refit without each pilot row (unpenalised intercept) for every penalty."""
    table, text, gain = planted(noise=0.3)
    pilot = sample_pilot(N, 60, seed=2)
    cfg = SelectionConfig(pilot_size=60, chunk_rows=500)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], cfg)
    design = _design(model.quantile, model.embedding_mean, table.values[pilot], text[pilot])
    y = gain[pilot]
    errors = []
    for alpha in cfg.alphas(60):
        squared = []
        for left_out in range(60):
            keep = np.arange(60) != left_out
            x_mean, y_mean = design[keep].mean(0), y[keep].mean()
            centred = design[keep] - x_mean
            weights = np.linalg.solve(
                centred.T @ centred + alpha * np.eye(design.shape[1]),
                centred.T @ (y[keep] - y_mean),
            )
            squared.append((y_mean + (design[left_out] - x_mean) @ weights - y[left_out]) ** 2)
        errors.append(np.mean(squared))
    assert int(np.argmin(errors)) == model.report.alpha_index
    spread = ((y - y.mean()) ** 2).mean()
    np.testing.assert_allclose(
        model.report.loo_r2, 1.0 - min(errors) / spread, rtol=1e-4, atol=1e-6
    )


def test_the_fit_is_deterministic_and_does_not_depend_on_the_order_of_the_pilot() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=3)
    first = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    again = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    shuffled = np.random.default_rng(0).permutation(300)
    other = GainRegressor.fit(table, text, pilot[shuffled], gain[pilot][shuffled], config())
    for model in (again, other):
        np.testing.assert_array_equal(model.coef, first.coef)
        assert model.intercept == first.intercept and model.alpha == first.alpha


def test_predictions_do_not_depend_on_the_block_size() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=3)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    whole = model.predict(table, text)
    model.config = SelectionConfig(pilot_size=300, chunk_rows=77)
    np.testing.assert_allclose(model.predict(table, text), whole, rtol=1e-12, atol=1e-12)


def test_prediction_refuses_other_columns_and_other_row_counts() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=3)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    renamed = FeatureTable(tuple(f"g{i}" for i in range(FEATURES)), table.values)
    with pytest.raises(IntegrityError, match="feature columns differ"):
        model.predict(renamed, text)
    with pytest.raises(IntegrityError, match="text vectors"):
        model.predict(table, text[:-1])


def test_a_fit_needs_one_finite_label_per_pilot_row() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=3)
    with pytest.raises(IntegrityError, match="labels"):
        GainRegressor.fit(table, text, pilot, gain[pilot][:-1], config())
    broken = gain[pilot].copy()
    broken[0] = np.nan
    with pytest.raises(IntegrityError, match="not finite"):
        GainRegressor.fit(table, text, pilot, broken, config())
    with pytest.raises(IntegrityError, match="all equal"):
        GainRegressor.fit(table, text, pilot, np.zeros(300), config())


def test_a_saved_model_predicts_exactly_what_the_fitted_model_did(tmp_path: Path) -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=4)
    model = GainRegressor.fit(table, text, pilot, gain[pilot], config())
    loaded = GainRegressor.load(model.save(tmp_path / "gain_model"))
    np.testing.assert_array_equal(loaded.predict(table, text), model.predict(table, text))
    assert loaded.report == model.report and loaded.config == model.config
    assert loaded.feature_names == model.feature_names
    record = json.loads((tmp_path / "gain_model" / MODEL_JSON).read_text())
    assert record["schema"] == "gain-model-v1" and record["report"]["alpha"] == model.alpha


def test_a_model_file_of_another_schema_is_refused(tmp_path: Path) -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=4)
    directory = GainRegressor.fit(table, text, pilot, gain[pilot], config()).save(tmp_path / "m")
    record = json.loads((directory / MODEL_JSON).read_text())
    record["schema"] = "gain-model-v0"
    (directory / MODEL_JSON).write_text(json.dumps(record))
    with pytest.raises(IntegrityError, match="schema"):
        GainRegressor.load(directory)


def test_r2_is_one_for_the_truth_zero_for_the_mean_and_negative_for_worse() -> None:
    truth = np.random.default_rng(0).normal(size=100)
    assert r2(truth, truth) == 1.0
    assert abs(r2(truth, np.full(100, truth.mean()))) < 1e-12
    assert r2(truth, -truth) < 0


def test_a_fit_refuses_duplicate_pilot_rows() -> None:
    table, text, gain = planted()
    pilot = sample_pilot(N, 300, seed=3)
    duplicated = pilot.copy()
    duplicated[-1] = duplicated[0]  # one caption twice, counted twice in the ridge
    with pytest.raises(IntegrityError, match="not distinct"):
        GainRegressor.fit(table, text, duplicated, gain[duplicated], config())
    GainRegressor.fit(table, text, pilot, gain[pilot], config())  # distinct rows fit
