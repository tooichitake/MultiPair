"""The selection settings: the validated defaults and their checks."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.config import SelectionConfig


def test_the_defaults_are_the_validated_settings() -> None:
    config = SelectionConfig()
    assert (config.pilot_size, config.pilot_seed, config.tie_seed) == (5_000, 7, 9)
    assert (config.num_clusters, config.num_components, config.typicality_sample) == (
        500,
        16,
        100_000,
    )
    assert config.min_r2 == 0.35
    # the two shares of the priority order, read on COCO validation
    assert (config.poor_match_share, config.poor_match_pool_share) == (0.0737, 0.135)
    # the counts 20 and 5 of the COCO study as shares of its 542,401 captions
    assert config.rare_word_shares == (3.7e-5, 9.3e-6)


def test_the_ridge_grid_is_the_studys_relative_grid() -> None:
    """``n * 10 ** arange(-4, 3, 0.5)`` of ``pilot_gap_sklearn.py`` (14 penalties)."""
    expected = 1_000 * 10.0 ** np.arange(-4, 3, 0.5)
    assert (SelectionConfig().alphas(1_000) == expected).all()
    assert len(expected) == 14


@pytest.mark.parametrize(
    "change",
    [
        {"pilot_size": 1},
        {"alpha_exponents": ()},
        {"num_clusters": 0},
        {"typicality_sample": 10},
        {"chunk_rows": 0},
        {"min_r2": 1.0},
        {"poor_match_share": -0.1},
        {"poor_match_share": 1.5},
        {"poor_match_share": "0.07"},
        {"poor_match_pool_share": 1.01},
        {"poor_match_pool_share": float("nan")},
        {"poor_match_pool_share": True},
        {"rare_word_shares": (1e-6, 1e-5)},  # the second must not exceed the first
        {"rare_word_shares": (1e-5, 0.0)},
        {"rare_word_shares": (1.0, 1e-5)},
        {"rare_word_shares": (1e-5,)},
    ],
)
def test_invalid_settings_are_refused(change: dict) -> None:
    with pytest.raises(ValueError, match="SelectionConfig"):
        SelectionConfig(**change)
