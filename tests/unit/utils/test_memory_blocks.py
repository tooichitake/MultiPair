"""Block-wise reads: same values as a whole read, and memory maps are released behind them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.memory import gather_rows, iter_blocks, release_input


def test_blocks_cover_the_array_in_order_with_a_fresh_copy(tmp_path: Path) -> None:
    array = np.arange(50, dtype=np.float32).reshape(10, 5)
    blocks = list(iter_blocks(array, 4))
    assert [start for start, _ in blocks] == [0, 4, 8]
    assert (np.concatenate([block for _, block in blocks]) == array).all()
    blocks[0][1][0, 0] = -1.0
    assert array[0, 0] == 0.0  # the block is a copy


def test_a_memory_map_is_read_and_released_without_changing_the_values(tmp_path: Path) -> None:
    path = tmp_path / "x.npy"
    values = np.random.default_rng(0).normal(size=(300, 7)).astype(np.float32)
    np.save(path, values)
    mapped = np.load(path, mmap_mode="r")
    assert (np.concatenate([b for _, b in iter_blocks(mapped, 64, np.float64)]) == values).all()
    release_input(mapped)  # a second release is harmless
    release_input(values)  # an ordinary array is left alone
    assert (np.asarray(mapped) == values).all()  # pages come back on demand


def test_gather_rows_equals_fancy_indexing() -> None:
    array = np.random.default_rng(1).normal(size=(97, 4)).astype(np.float32)
    rows = np.array([0, 5, 6, 40, 96])
    assert (gather_rows(array, rows, chunk_rows=10) == array[rows]).all()
    assert gather_rows(array, np.array([], dtype=np.int64), chunk_rows=10).shape == (0, 4)


def test_gather_rows_takes_repeated_rows_and_rows_across_block_edges() -> None:
    array = np.arange(60, dtype=np.float32).reshape(20, 3)
    rows = np.array([0, 0, 4, 5, 5, 9, 10, 19])  # block edges at 5 and 10, a row twice
    assert (gather_rows(array, rows, chunk_rows=5) == array[rows]).all()


@pytest.mark.parametrize(
    "rows",
    [
        np.array([5, 3]),  # not ascending: the later block would leave row 0 uninitialised
        np.array([-1, 2]),
        np.array([2, 20]),  # outside the array
        np.array([[1, 2]]),  # not one-dimensional
        np.array([1.0, 2.0]),  # not integers
    ],
)
def test_gather_rows_refuses_rows_it_could_not_fill(rows: np.ndarray) -> None:
    array = np.arange(60, dtype=np.float32).reshape(20, 3)
    with pytest.raises(IntegrityError, match="gather_rows"):
        gather_rows(array, rows, chunk_rows=5)


def test_gather_rows_of_nothing_is_empty_whatever_the_dtype() -> None:
    array = np.arange(60, dtype=np.float32).reshape(20, 3)
    assert gather_rows(array, np.array([], dtype=np.float64), chunk_rows=5).shape == (0, 3)
