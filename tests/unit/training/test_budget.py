"""The step budget and the permutation stream of a fit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caption_curation.training.budget import FixedStepBudget, PermutationStream


def test_permutation_stream_is_deterministic_and_cycles(tmp_path: Path) -> None:
    budget = FixedStepBudget(reference_pairs=10, batch_size=4, windows=3)
    assert budget.total_steps == 6 and budget.milestones == (2, 4, 6)
    first = PermutationStream(tmp_path / "a", 5, 1234, budget)
    second = PermutationStream(tmp_path / "b", 5, 1234, budget)
    stream = np.concatenate([np.asarray(first.window(index)) for index in range(3)])
    again = np.concatenate([np.asarray(second.window(index)) for index in range(3)])
    np.testing.assert_array_equal(stream, again)
    for cycle in range(4):  # every complete cycle is a permutation of the population
        assert sorted(stream[5 * cycle : 5 * cycle + 5]) == list(range(5))
