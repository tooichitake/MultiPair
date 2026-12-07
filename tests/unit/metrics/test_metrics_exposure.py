"""The exposure of the captions: kept captions grouped by the number of pictures they have."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.metrics.exposure import exposure_by_pictures


def test_the_rows_count_captions_samples_and_long_captions_by_pictures_per_caption() -> None:
    # 8 captions: 0 and 5 have no pair; 1 has one picture; 2 and 3 have two; 4 has three;
    # 6 and 7 have two and one
    caption_row = np.asarray([1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 7], dtype=np.int32)
    long_caption = np.asarray([0, 0, 1, 0, 1, 1, 0, 1], dtype=bool)
    rows = exposure_by_pictures(
        caption_row, num_captions=8, long_caption=long_caption, min_words=11
    )
    assert [row["pictures_per_caption"] for row in rows] == [1, 2, 3]
    assert {row["long_caption_min_words"] for row in rows} == {11}
    one, two, three = rows
    assert (one["captions"], one["samples"], one["long_captions"]) == (2, 2, 1)  # captions 1, 7
    assert (two["captions"], two["samples"], two["long_captions"]) == (3, 6, 1)  # 2, 3, 6
    assert (three["captions"], three["samples"], three["long_captions"]) == (1, 3, 1)  # 4
    kept, samples = 6, 11
    assert one["share_of_kept_captions"] == 2 / kept and three["share_of_samples"] == 3 / samples
    assert two["share_long_captions"] == 1 / 3
    assert sum(row["share_of_kept_captions"] for row in rows) == pytest.approx(1.0)
    assert sum(row["share_of_samples"] for row in rows) == pytest.approx(1.0)


def test_an_arm_with_one_picture_per_caption_has_one_row_and_no_pair_no_row() -> None:
    rows = exposure_by_pictures(
        np.asarray([0, 2, 3]),
        num_captions=5,
        long_caption=np.asarray([1, 0, 0, 1, 0], bool),
        min_words=7,
    )
    assert len(rows) == 1 and rows[0]["share_of_samples"] == 1.0
    assert rows[0]["long_captions"] == 2
    nothing = exposure_by_pictures(
        np.empty(0, int), num_captions=2, long_caption=np.zeros(2, bool), min_words=7
    )
    assert nothing == []


def test_a_caption_row_outside_the_captions_and_a_misshapen_class_are_refused() -> None:
    with pytest.raises(ValueError, match="outside"):
        exposure_by_pictures(
            np.asarray([0, 5]), num_captions=3, long_caption=np.zeros(3, bool), min_words=7
        )
    with pytest.raises(ValueError, match="one flag per caption"):
        exposure_by_pictures(
            np.asarray([0]), num_captions=3, long_caption=np.zeros(2, bool), min_words=7
        )
