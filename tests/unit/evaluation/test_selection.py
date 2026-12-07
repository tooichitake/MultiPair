"""The window a benchmark is read at: the highest CIDEr, the earliest of equal ones."""

from __future__ import annotations

import pytest

from caption_curation.evaluation.selection import (
    SELECTION_METRIC,
    WindowChoice,
    choose_all,
    choose_window,
)
from caption_curation.utils.integrity import IntegrityError


def row(window: int, **cider: float) -> dict:
    return {"window": window, "step": 10 * window, SELECTION_METRIC: cider}


ROWS = [
    row(1, coco=0.80, flickr30k=0.40, nocaps=0.50, **{"nocaps-in": 0.9}),
    row(2, coco=1.00, flickr30k=0.45, nocaps=0.55, **{"nocaps-in": 0.1}),
    row(3, coco=1.00, flickr30k=0.50, nocaps=0.54, **{"nocaps-in": 0.2}),
    row(4, coco=0.90, flickr30k=0.50, nocaps=0.54, **{"nocaps-in": 0.3}),
]


def test_the_choice_is_the_highest_cider_of_the_benchmark() -> None:
    assert choose_window(ROWS, "flickr30k") == WindowChoice(3, 30, 0.50)
    assert choose_window(ROWS, "nocaps") == WindowChoice(2, 20, 0.55)


def test_a_tie_takes_the_earliest_window() -> None:
    assert choose_window(ROWS, "coco") == WindowChoice(2, 20, 1.00)  # windows 2 and 3 tie
    assert choose_window(ROWS[2:], "flickr30k") == WindowChoice(3, 30, 0.50)  # 3 and 4 tie


def test_the_benchmarks_are_chosen_independently_in_the_order_given() -> None:
    chosen = choose_all(ROWS, ["nocaps", "coco", "flickr30k"])
    assert list(chosen) == ["nocaps", "coco", "flickr30k"]
    assert [choice.window for choice in chosen.values()] == [2, 2, 3]


def test_a_fit_without_windows_has_no_choice() -> None:
    with pytest.raises(IntegrityError, match="no chosen window"):
        choose_window([], "coco")
