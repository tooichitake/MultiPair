"""The settings of the method's render selection (``SelectionConfig``, stage 03 and the priority
order of stage 04). The pair construction has no settings: it is the method (``pairing``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Ridge penalties are ``pilot_size * 10 ** exponent`` (relative to the mean eigenvalue of the
# standardized design, which is about the number of pilot rows): 14 values from 1e-4 to 10**2.5.
ALPHA_EXPONENTS = tuple(-4.0 + 0.5 * step for step in range(14))


def _is_share(value: object) -> bool:
    """Whether ``value`` is a number in ``[0, 1]`` (a share of the captions)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


@dataclass(frozen=True)
class SelectionConfig:
    """The settings of the render selector (``[selection]``, stage 03). Every default is the
    setting the selector study validated, except ``pilot_size`` and the two shares of the priority
    order; the comment of a field names the decision it carries. The share of the
    captions an arm renders is not here: the arm's registry recipe states it
    (``registry.SelectionRecipe.share``)."""

    # --- the pilot ---------------------------------------------------------------------------
    # Uniformly drawn captions rendered first; their renders are inside the arm's render count.
    # 5,000 pilot captions: the ridge fits a pilot of 5,000 better than one of 1,000
    # (leave-one-out R^2 0.58 against 0.45 on COCO).
    pilot_size: int = 5_000
    # The study's validated pilot draw (select_final.py --seed 7). The experiment seed (1234) is
    # not used here so that COCO reproduces the validated set; a new source may change it.
    pilot_seed: int = 7
    tie_seed: int = 9  # seed of the 1e-9 jitter that breaks ties of the rank-sum score
    tie_scale: float = 1e-9  # size of that jitter
    # Seed of the uniform draw of the ``random`` selector (the repair_random arm): a permutation
    # of the captions of which a share is a prefix, so the sets of larger shares contain the
    # smaller ones. A choice, not a validated setting: the study's random baseline
    # was one fixed subset.
    random_seed: int = 11

    # --- the priority order -------------------------------------------------------------------
    # Read by the selector ``priority`` alone (``selection.priority``, stage 04); no other selector
    # and nothing stage 03 writes depends on them. Both are shares of the source's captions, so a
    # source is judged by its own size and scores; their values were read on COCO validation in
    # the improvement loop, not fitted on another source.
    # The poorly matched group: the first ``round(poor_match_share x captions)`` captions of the
    # learned order that are in the poorly matched pool are rendered before any long caption.
    # 0.0737: 39,975 of the 542,401 COCO captions, the 40,000 of the analysis' rule S2 rounded to a
    # share. A form of the group as a share of the render budget was read worse and is not kept.
    poor_match_share: float = 0.0737
    # The poorly matched pool: the ``round(poor_match_pool_share x captions)`` captions whose best
    # SD round-trip score is lowest (ties in row order), the captions the SD pool serves worst.
    # 0.135: 73,224 of the COCO captions, about the share that lies below the first-flow cut of
    # the 20 % arm (13.5 %).
    poor_match_pool_share: float = 0.135

    # --- the ridge selector -----------------------------------------------------------------
    alpha_exponents: tuple[float, ...] = ALPHA_EXPONENTS  # RidgeCV grid, scaled by pilot_size
    num_quantiles: int = 1_000  # QuantileTransformer (output: normal) on the render-free features
    quantile_subsample: int = 200_000  # rows the quantile transformer is fitted on
    quantile_seed: int = 0  # seed of the quantile transformer's subsample
    embedding_mean_rows: int = 20_000  # rows whose mean centres the SigLIP2 text vector
    # Alert threshold of the leave-one-out R2 of the pilot (the only quality number a new source
    # can report: it has no label outside the pilot). Proposed from 12 pilot draws on COCO
    # (1,000 captions each): leave-one-out R2 0.47 +- 0.03 (minimum 0.42), held-out R2 0.46 +- 0.01;
    # with the 5,000 pilot the leave-one-out R2 on COCO is 0.58 (bar unchanged).
    min_r2: float = 0.35

    # --- features ---------------------------------------------------------------------------
    num_clusters: int = 500  # k-means centres per embedding space
    num_components: int = 16  # principal components per embedding space
    typicality_sample: int = 100_000  # rows the k-means and the PCA are fitted on
    typicality_seed: int = 0  # seed of that subsample
    kmeans_batch_size: int = 8_192  # mini-batch size of the k-means
    kmeans_max_iter: int = 60  # iteration cap of the k-means
    # The two rare-word counts of the text features: a word is rare (``n_rare``) or very rare
    # (``n_very_rare``) when it occurs at most ``max(1, floor(share x captions))`` times in the
    # source's captions. 3.7e-5 and 9.3e-6 are the counts 20 and 5 of the feature study on COCO's
    # 542,401 captions written as shares of the caption count (on COCO the thresholds stay 20 and
    # 5); a dimensionless share read on COCO, so that no dataset constant enters. They change the
    # features, so they belong to the stage-03 identity.
    rare_word_shares: tuple[float, float] = (3.7e-5, 9.3e-6)
    poor_quantile: float = 0.30  # captions below it count as poorly served (hubness columns)
    chunk_rows: int = 50_000  # rows per streamed block (bounds the resident memory)

    def __post_init__(self) -> None:
        checks = {
            "pilot_size must be at least 2": self.pilot_size >= 2,
            "alpha_exponents must not be empty": len(self.alpha_exponents) > 0,
            "num_clusters must be positive": self.num_clusters > 0,
            "num_components must be positive": self.num_components > 0,
            "typicality_sample must cover num_clusters": self.typicality_sample
            >= self.num_clusters,
            "num_quantiles must be at least 2": self.num_quantiles >= 2,
            "chunk_rows must be positive": self.chunk_rows > 0,
            "min_r2 must be below 1": self.min_r2 < 1.0,
            "poor_match_share must lie in [0, 1]": _is_share(self.poor_match_share),
            "poor_match_pool_share must lie in [0, 1]": _is_share(self.poor_match_pool_share),
            "rare_word_shares must be (first, second) with 0 < second <= first < 1": (
                len(self.rare_word_shares) == 2
                and 0.0 < self.rare_word_shares[1] <= self.rare_word_shares[0] < 1.0
            ),
        }
        for message, holds in checks.items():
            if not holds:
                raise ValueError(f"SelectionConfig: {message}")

    def alphas(self, pilot_rows: int) -> np.ndarray:
        """The ridge penalties for a pilot of ``pilot_rows`` rows."""
        return pilot_rows * 10.0 ** np.asarray(self.alpha_exponents, dtype=np.float64)
