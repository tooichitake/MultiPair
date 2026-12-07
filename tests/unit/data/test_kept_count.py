"""SynC's retained count: a floor, kept exactly because every arm must have SynC's pair count."""

from __future__ import annotations

import pytest

from caption_curation.data.pairs import kept_count


def test_the_two_real_counts() -> None:
    assert kept_count(542_401, 0.9) == 488_160  # COCO: 488,160.9 floored
    assert kept_count(200_000, 0.9) == 180_000  # CC3M-size source: 180,000.00000000003 floored


@pytest.mark.parametrize(
    ("num_items", "ratio", "count"),
    [(1, 0.9, 0), (10, 0.55, 5), (999, 1.0, 999), (123_457, 0.8, 98_765)],
)
def test_it_floors_and_never_rounds_up(num_items: int, ratio: float, count: int) -> None:
    assert kept_count(num_items, ratio) == count


def test_the_render_count_of_a_share_rounds_like_the_pair_count() -> None:
    """The captions that get a render are ``kept_count`` of the arm's share: COCO 108,480 of
    542,401 at 20 % (27,120 at 5 %, 216,960 at 40 %); half-even rounding (5 % of 70 captions gave
    4, of 50 gave 2) is not used."""
    assert [kept_count(542_401, share) for share in (0.05, 0.20, 0.40)] == [
        27_120,
        108_480,
        216_960,
    ]
    assert [kept_count(n, 0.05) for n in (10, 30, 50, 70, 99, 100)] == [0, 1, 2, 3, 4, 5]
    counts = [kept_count(144_541, share) for share in (0.05, 0.10, 0.20)]
    assert counts == sorted(counts) and counts[0] == 7_227  # a larger share never asks for fewer
