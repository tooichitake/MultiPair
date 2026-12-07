"""The pilot: a reproducible uniform draw whose renders fit inside num_renders."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.selection.pilot import check_pilot, sample_pilot
from caption_curation.utils.integrity import IntegrityError


def test_the_pilot_is_sorted_distinct_and_inside_the_corpus() -> None:
    pilot = sample_pilot(10_000, 500, seed=7)
    assert pilot.dtype == np.int64 and len(pilot) == 500
    assert (np.diff(pilot) > 0).all()
    assert pilot.min() >= 0 and pilot.max() < 10_000


def test_the_same_seed_gives_the_same_pilot_and_another_seed_another() -> None:
    assert (sample_pilot(5_000, 100, 3) == sample_pilot(5_000, 100, 3)).all()
    assert (sample_pilot(5_000, 100, 3) != sample_pilot(5_000, 100, 4)).any()


def test_the_pilot_equals_the_studys_draw() -> None:
    """The study drew ``np.sort(default_rng(7).choice(542401, 1000, replace=False))``."""
    expected = np.sort(np.random.default_rng(7).choice(542_401, 1_000, replace=False))
    assert (sample_pilot(542_401, 1_000, 7) == expected).all()


def test_every_caption_is_equally_likely_to_be_in_the_pilot() -> None:
    """Over many draws each row is included with probability size / n (no position favoured)."""
    n, size, draws = 200, 20, 3_000
    counts = np.zeros(n)
    for seed in range(draws):
        counts[sample_pilot(n, size, seed)] += 1
    expected = draws * size / n  # 300 inclusions per row, standard deviation about 16
    assert abs(counts.mean() - expected) < 1e-9
    assert np.abs(counts - expected).max() < 5 * np.sqrt(expected)
    # the first and the last quarter of the rows are drawn equally often
    assert abs(counts[:50].sum() - counts[-50:].sum()) < 6 * np.sqrt(counts[:50].sum())


def test_a_pilot_larger_than_the_corpus_stops_with_a_repair_hint() -> None:
    with pytest.raises(IntegrityError, match="cannot be drawn"):
        sample_pilot(50, 51, seed=0)


def test_the_pilot_must_fit_inside_num_renders() -> None:
    pilot = sample_pilot(1_000, 50, seed=0)
    check_pilot(pilot, 1_000, num_renders=50)  # num_renders may equal the pilot
    with pytest.raises(IntegrityError, match="larger than num_renders"):
        check_pilot(pilot, 1_000, num_renders=49)
    with pytest.raises(IntegrityError, match="outside the corpus"):
        check_pilot(np.array([0, 1_000]), 1_000, num_renders=10)
    with pytest.raises(IntegrityError, match="distinct"):
        check_pilot(np.array([3, 3]), 1_000, num_renders=10)
