"""The gain regressor: a ridge on the render-free features and the SigLIP2 text vector.

The model of the 2026-11-06 study (``pilot_gap_sklearn.py``), fitted on the pilot's labels:

    x = [ quantile-normal(101 render-free features) | (siglip_text - mean) * sqrt(dim) ]
    gain_hat = x . coef + intercept

The quantile transform is fitted on the pilot's feature rows (as the study's scikit-learn pipeline
does: ``Pipeline.fit`` refits its transformers on the labelled rows), so a caption outside the
pilot's range is clipped to the extreme quantile; the ridge penalty is chosen by scikit-learn's
built-in leave-one-out (generalised cross-validation) over a grid scaled by the pilot size. A new
source has no label outside its pilot, so the report carries the leave-one-out R2 of the pilot: the
one quality number that exists there.

The fitted model is plain arrays plus JSON (quantile table, embedding mean, coefficients): no
pickle.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer

from ..config import SelectionConfig
from ..utils.integrity import require, warn_if_differs
from ..utils.io import load_npz, read_json, save_npz, write_json
from ..utils.memory import gather_rows, iter_blocks
from .features import FeatureTable

logger = logging.getLogger(__name__)

SCHEMA = "gain-model-v1"
MODEL_JSON, MODEL_NPZ = "model.json", "model.npz"


def r2(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Coefficient of determination (1 is perfect, 0 is the mean, negative is worse)."""
    truth = np.asarray(truth, dtype=np.float64)
    residual = ((truth - np.asarray(predicted, dtype=np.float64)) ** 2).sum()
    return float(1.0 - residual / ((truth - truth.mean()) ** 2).sum())


@dataclass(frozen=True)
class FitReport:
    """What the fit measured on the pilot (all numbers are about the pilot's own rows)."""

    pilot_size: int
    n_columns: int
    alpha: float
    alpha_index: int
    loo_r2: float  # leave-one-out R2 of the pilot at the chosen penalty
    train_r2: float
    label_mean: float
    label_std: float
    sklearn_version: str


def _design(quantile, embedding_mean: np.ndarray, features: np.ndarray, text_block) -> np.ndarray:
    """``[n, d_features + d_text]`` float64 design of a block of captions: the quantile-normal
    features, then the centred text vector scaled by ``sqrt(dim)`` (the whole vector block weighs
    about like ``dim`` unit-variance columns under the common ridge penalty)."""
    centred = np.asarray(text_block, dtype=np.float32) - embedding_mean
    scale = np.sqrt(len(embedding_mean))
    return np.hstack([quantile.transform(features), centred.astype(np.float64) * scale])


class GainRegressor:
    """A fitted ridge gain regressor (``fit`` builds one, ``load`` restores one)."""

    def __init__(
        self,
        *,
        feature_names: tuple[str, ...],
        quantile_table: np.ndarray,
        quantile_references: np.ndarray,
        embedding_mean: np.ndarray,
        coef: np.ndarray,
        intercept: float,
        report: FitReport,
        config: SelectionConfig,
    ) -> None:
        self.feature_names = feature_names
        self.quantile_table = quantile_table
        self.quantile_references = quantile_references
        self.embedding_mean = embedding_mean
        self.coef = coef
        self.intercept = float(intercept)
        self.report = report
        self.config = config
        self._quantile = None  # built on first use

    @property
    def alpha(self) -> float:
        return self.report.alpha

    # ------------------------------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        table: FeatureTable,
        text_vectors: np.ndarray,
        pilot_rows: np.ndarray,
        gain: np.ndarray,
        config: SelectionConfig,
    ) -> GainRegressor:
        """Fit on the pilot. ``table`` and ``text_vectors`` (``[N, d]``, SigLIP2 text) cover all
        captions; ``gain[i]`` is the label of caption ``pilot_rows[i]``."""
        pilot_rows = np.asarray(pilot_rows, dtype=np.int64)
        gain = np.asarray(gain, dtype=np.float64)
        require(
            len(pilot_rows) == len(gain) and len(pilot_rows) >= 2,
            f"{len(pilot_rows)} pilot rows but {len(gain)} labels",
            repair="Pass one label per pilot row, in the same order",
        )
        require(
            bool(np.isfinite(gain).all()) and len(table) == len(text_vectors),
            "The labels are not finite or the text vectors do not cover the feature rows",
            repair="Recompute the labels; pass the vectors of the same captions",
        )
        require(
            float(gain.std()) > 0.0,
            "The pilot's labels are all equal, so there is nothing to predict",
            repair="Check that the renders differ from the pool pictures and were encoded",
        )
        require(
            len(np.unique(pilot_rows)) == len(pilot_rows),
            "The pilot rows are not distinct: a caption would be counted twice in the fit",
            repair="Draw the pilot with selection.sample_pilot (a draw without replacement)",
        )
        order = np.argsort(pilot_rows, kind="stable")  # the ridge does not care; gather needs it
        pilot_rows, gain = pilot_rows[order], gain[order]

        pilot_features = table.values[pilot_rows]
        quantile = QuantileTransformer(
            n_quantiles=min(config.num_quantiles, len(pilot_rows)),  # sklearn's own cap
            output_distribution="normal",
            subsample=config.quantile_subsample,
            random_state=config.quantile_seed,
        ).fit(pilot_features)
        head = np.array(text_vectors[: config.embedding_mean_rows], dtype=np.float32)
        embedding_mean = head.mean(0)
        pilot_text = gather_rows(text_vectors, pilot_rows, config.chunk_rows, np.float32)

        design = _design(quantile, embedding_mean, pilot_features, pilot_text)
        ridge = RidgeCV(alphas=config.alphas(len(pilot_rows)), store_cv_results=True)
        ridge.fit(design, gain)
        alpha_index = int(np.flatnonzero(np.asarray(ridge.alphas) == ridge.alpha_)[0])
        coef = np.asarray(ridge.coef_, dtype=np.float64)
        intercept = float(ridge.intercept_)
        spread = ((gain - gain.mean()) ** 2).mean()
        report = FitReport(
            pilot_size=len(pilot_rows),
            n_columns=design.shape[1],
            alpha=float(ridge.alpha_),
            alpha_index=alpha_index,
            loo_r2=float(1.0 - ridge.cv_results_[:, alpha_index].mean() / spread),
            train_r2=r2(gain, design @ coef + intercept),
            label_mean=float(gain.mean()),
            label_std=float(gain.std()),
            sklearn_version=sklearn.__version__,
        )
        model = cls(
            feature_names=table.names,
            quantile_table=quantile.quantiles_,
            quantile_references=quantile.references_,
            embedding_mean=embedding_mean,
            coef=coef,
            intercept=intercept,
            report=report,
            config=config,
        )
        model._quantile = quantile
        logger.info(
            "gain model: %d pilot rows, alpha %.4g, leave-one-out R2 %.3f, train R2 %.3f",
            report.pilot_size,
            report.alpha,
            report.loo_r2,
            report.train_r2,
        )
        return model

    def check(self) -> None:
        """Stop when the leave-one-out R2 of the pilot is below ``config.min_r2``."""
        require(
            self.report.loo_r2 >= self.config.min_r2,
            f"The gain model explains too little of the pilot (leave-one-out R2 "
            f"{self.report.loo_r2:.3f} < {self.config.min_r2})",
            repair="Check the pilot labels and the features; a larger selection.pilot_size helps",
        )

    # ------------------------------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------------------------------

    @property
    def quantile(self) -> QuantileTransformer:
        if self._quantile is None:  # restore the fitted transformer from its table
            quantile = QuantileTransformer(
                n_quantiles=self.config.num_quantiles,
                output_distribution="normal",
                subsample=self.config.quantile_subsample,
                random_state=self.config.quantile_seed,
            )
            quantile.quantiles_ = self.quantile_table
            quantile.references_ = self.quantile_references
            quantile.n_quantiles_ = len(self.quantile_references)
            quantile.n_features_in_ = self.quantile_table.shape[1]
            self._quantile = quantile
        return self._quantile

    def predict(self, table: FeatureTable, text_vectors: np.ndarray) -> np.ndarray:
        """The predicted gain of every caption in ``table`` (float64, ``[N]``)."""
        require(
            table.names == self.feature_names,
            "The feature columns differ from the ones the model was fitted on",
            repair="Compute the table with selection.compute_features and the same SelectionConfig",
        )
        require(
            len(table) == len(text_vectors),
            f"{len(table)} feature rows but {len(text_vectors)} text vectors",
            repair="Pass the vectors of the same captions in the same order",
        )
        out = np.empty(len(table), dtype=np.float64)
        for start, block in iter_blocks(text_vectors, self.config.chunk_rows, np.float32):
            stop = start + len(block)
            out[start:stop] = (
                _design(self.quantile, self.embedding_mean, table.values[start:stop], block)
                @ self.coef
            )
        return out + self.intercept

    # ------------------------------------------------------------------------------------------
    # Persistence (JSON + NPZ, no pickle)
    # ------------------------------------------------------------------------------------------

    def save(self, directory: Path | str) -> Path:
        directory = Path(directory)
        save_npz(
            directory / MODEL_NPZ,
            quantile_table=self.quantile_table,
            quantile_references=self.quantile_references,
            embedding_mean=self.embedding_mean,
            coef=self.coef,
        )
        write_json(
            directory / MODEL_JSON,
            {
                "schema": SCHEMA,
                "feature_names": list(self.feature_names),
                "intercept": self.intercept,
                "report": asdict(self.report),
                "config": asdict(self.config),
            },
        )
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> GainRegressor:
        directory = Path(directory)
        record = read_json(directory / MODEL_JSON)
        require(
            record.get("schema") == SCHEMA,
            f"{directory / MODEL_JSON} has schema {record.get('schema')!r}, expected {SCHEMA!r}",
            repair="Fit the gain model again",
        )
        warn_if_differs(
            "sklearn_version",
            record["report"]["sklearn_version"],
            sklearn.__version__,
            message="The gain model was fitted with another scikit-learn version",
        )
        arrays = load_npz(directory / MODEL_NPZ)
        return cls(
            feature_names=tuple(record["feature_names"]),
            quantile_table=arrays["quantile_table"],
            quantile_references=arrays["quantile_references"],
            embedding_mean=arrays["embedding_mean"],
            coef=arrays["coef"],
            intercept=record["intercept"],
            report=FitReport(**record["report"]),
            config=SelectionConfig(**_config_fields(record["config"])),
        )


def _config_fields(record: dict) -> dict:
    fields = dict(record)
    for key in ("alpha_exponents", "rare_word_shares"):
        fields[key] = tuple(fields[key])  # JSON stores a list
    return fields
