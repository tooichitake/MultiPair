"""Fixed optimizer-step budget and the persisted continuous permutation stream.

Every method of a source trains ``windows * floor(reference pairs / batch)`` optimizer steps, in
windows of ``floor(reference pairs / batch)`` steps with every benchmark decoded after each; the
reference is the SynC retained count. The data order is a continuous stream of full permutations
of the method's pairs, each drawn from a private PCG64 generator seeded by SHA-256(seed, cycle) —
never from the model RNG — and cut into windows that are saved as ``permutation_window_XX.npy``.
Tails carry over batch and window boundaries.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..utils.integrity import require
from ..utils.io import read_json, save_npy, write_json

# Salt of the private data-order generator: only a name. It is part of the identity of every
# persisted window file and fixes the data order of every fit (the stored fits of the regression
# fixtures depend on it), so it keeps its value.
CYCLE_SALT = "r10-private-data-cycle"


@dataclass(frozen=True)
class FixedStepBudget:
    reference_pairs: int
    batch_size: int
    windows: int

    def __post_init__(self) -> None:
        require(
            self.reference_pairs >= self.batch_size > 0 and self.windows > 0,
            "The step budget needs at least one full reference batch and one window",
            repair="Check the reference arm's pairs, [training] windows and the batch_size of "
            "the captioner's section ([pcmnet] or [viecap])",
        )

    @property
    def steps_per_window(self) -> int:
        return self.reference_pairs // self.batch_size

    @property
    def total_steps(self) -> int:
        return self.windows * self.steps_per_window

    @property
    def milestones(self) -> tuple[int, ...]:
        return tuple(self.steps_per_window * index for index in range(1, self.windows + 1))

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "steps_per_window": self.steps_per_window,
            "total_steps": self.total_steps,
            "milestones": list(self.milestones),
        }


class PermutationStream:
    """Consecutive windows of full permutations of ``population`` pairs."""

    def __init__(
        self, directory: Path, population: int, seed: int, budget: FixedStepBudget
    ) -> None:
        require(
            population > 0,
            "A fit needs at least one training pair",
            repair="Check the method's pairs",
        )
        self.directory, self.population, self.seed, self.budget = (
            Path(directory),
            population,
            seed,
            budget,
        )

    def _cycle(self, cycle: int) -> np.ndarray:
        digest = sha256(
            json.dumps([self.seed, cycle, CYCLE_SALT], separators=(",", ":")).encode()
        ).digest()
        return np.random.Generator(
            np.random.PCG64(int.from_bytes(digest[:16], "little"))
        ).permutation(self.population)

    def window(self, index: int) -> np.ndarray:
        require(
            0 <= index < self.budget.windows,
            f"Window {index} is outside the budget",
            repair="Check the training budget",
        )
        count = self.budget.steps_per_window * self.budget.batch_size
        path = self.directory / f"permutation_window_{index:02d}.npy"
        sidecar = path.with_suffix(".json")
        expected = {
            "population": self.population,
            "seed": self.seed,
            "window": index,
            "global_sample_start": index * count,
            "sample_count": count,
        }
        if path.is_file():
            require(
                sidecar.is_file() and read_json(sidecar) == expected,
                f"{path} belongs to another population, seed or window size",
                repair=f"Move {path.parent} aside and restart the fit",
            )
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            require(
                values.shape == (count,) and values.dtype == np.int64,
                f"{path} has a wrong shape",
                repair=f"Delete {path} (it is recomputed exactly)",
            )
            return values
        values = np.empty(count, dtype=np.int64)
        written, position = 0, index * count
        while written < count:
            cycle, offset = divmod(position, self.population)
            size = min(count - written, self.population - offset)
            values[written : written + size] = self._cycle(cycle)[offset : offset + size]
            written += size
            position += size
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(sidecar, expected)
        save_npy(path, values)
        return np.load(path, mmap_mode="r", allow_pickle=False)
