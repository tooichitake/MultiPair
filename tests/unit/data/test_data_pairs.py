"""Row selection and lookup on ``Pairs``."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from caption_curation.data.pairs import Pairs
from caption_curation.utils.integrity import IntegrityError


def pairs() -> Pairs:
    return Pairs(
        np.array([1, 3, 4, 8], dtype=np.int32),
        np.array([10, 30, 40, 80], dtype=np.int64),
        np.array([0, 1, 2, -1], dtype=np.int16),
        np.array([0.9, 0.8, 0.7, np.nan], dtype=np.float32),
        np.array([0, 0, 0, 1], dtype=np.int8),
    )


def test_subset_takes_the_rows_of_a_mask_or_of_positions() -> None:
    chosen = pairs().subset(np.array([True, False, True, True]))
    assert chosen.caption_row.tolist() == [1, 4, 8] and chosen.image_row.tolist() == [10, 40, 80]
    assert chosen.origin.tolist() == [0, 0, 1] and chosen.rank.tolist() == [0, 2, -1]
    by_position = pairs().subset(np.flatnonzero(np.isin(pairs().caption_row, [3, 8])))
    assert by_position.caption_row.tolist() == [3, 8] and len(by_position) == 2
    assert chosen.caption_row.dtype == np.int32 and chosen.score.dtype == np.float32


def with_roles() -> Pairs:
    """Captions 1 and 4 have an own picture (role 1) and another caption's (role 2); caption 3
    has only the latter."""
    return Pairs(
        np.array([1, 1, 3, 4, 4], dtype=np.int32),
        np.array([1, 77, 30, 4, 90], dtype=np.int64),
        np.array([0, 3, 1, 0, 2], dtype=np.int16),
        np.array([0.9, 0.8, 0.85, 0.95, 0.8], dtype=np.float32),
        np.array([0, 0, 0, 0, 1], dtype=np.int8),
        np.array([1, 2, 2, 1, 2], dtype=np.int8),
    )


def test_pairs_without_a_role_column_round_trip_with_the_five_columns(tmp_path) -> None:
    path = pairs().save(tmp_path / "pairs.npz")
    with np.load(path) as archive:
        assert sorted(archive.files) == ["caption_row", "image_row", "origin", "rank", "score"]
    loaded = Pairs.load(path)
    assert loaded.role is None and len(loaded) == 4
    np.testing.assert_array_equal(loaded.image_row, pairs().image_row)
    loaded.validate(caption_count=9, image_count=81)


def test_pairs_with_a_role_column_round_trip_with_the_six_columns(tmp_path) -> None:
    path = with_roles().save(tmp_path / "pairs.npz")
    with np.load(path) as archive:
        assert "role" in archive.files and archive["role"].dtype == np.int8
    loaded = Pairs.load(path)
    assert loaded.role is not None and loaded.role.tolist() == [1, 2, 2, 1, 2]
    np.testing.assert_array_equal(loaded.caption_row, with_roles().caption_row)
    loaded.validate(caption_count=9, image_count=100)


def test_a_caption_may_have_several_pairs_when_no_picture_repeats() -> None:
    with_roles().validate(caption_count=9, image_count=100)  # caption rows 1, 1, 3, 4, 4
    from_assignment = Pairs.from_assignment(np.array([5, -1, 7]), np.array([0, -1, 1]), np.zeros(3))
    from_assignment.validate(caption_count=3, image_count=8)  # the one-picture layout stays valid


def repeated() -> Pairs:
    """The layout of the construction ``one_image``: captions 1 and 4 list their one pair twice."""
    return Pairs(
        np.array([1, 1, 3, 4, 4], dtype=np.int32),
        np.array([77, 77, 30, 4, 4], dtype=np.int64),
        np.array([3, 3, 1, 0, 0], dtype=np.int16),
        np.array([0.8, 0.8, 0.85, 0.95, 0.95], dtype=np.float32),
        np.array([0, 0, 0, 0, 0], dtype=np.int8),
        np.array([2, 2, 2, 1, 1], dtype=np.int8),
    )


def test_a_repeated_pair_is_valid_only_where_the_reader_names_the_layout(tmp_path) -> None:
    repeated().validate(caption_count=9, image_count=100, repeated=True)
    with pytest.raises(IntegrityError, match="same picture"):
        repeated().validate(caption_count=9, image_count=100)
    # under that layout a caption has one pair: two pictures, or one picture with two records
    with pytest.raises(IntegrityError, match="two different pairs"):
        with_roles().validate(caption_count=9, image_count=100, repeated=True)
    for column, values in (("rank", [3, 2, 1, 0, 0]), ("role", [2, 1, 2, 1, 1])):
        other = dataclasses.replace(repeated(), **{column: np.array(values, dtype=np.int8)})
        with pytest.raises(IntegrityError, match="two different pairs"):
            other.validate(caption_count=9, image_count=100, repeated=True)
    # one pair per caption is valid under both layouts, and the file keeps the repeated rows
    single = with_roles().subset(np.array([0, 2, 3]))
    single.validate(caption_count=9, image_count=100)
    single.validate(caption_count=9, image_count=100, repeated=True)
    loaded = Pairs.load(repeated().save(tmp_path / "pairs.npz"))
    assert loaded.caption_row.tolist() == [1, 1, 3, 4, 4] and len(loaded) == 5
    loaded.validate(caption_count=9, image_count=100, repeated=True)


def test_the_same_picture_twice_for_one_caption_is_refused() -> None:
    twice = dataclasses.replace(with_roles(), image_row=np.array([1, 1, 30, 4, 90]))
    with pytest.raises(IntegrityError, match="same picture"):
        twice.validate(caption_count=9, image_count=100)
    # the same picture for two different captions is a reuse, not an error
    shared = dataclasses.replace(with_roles(), image_row=np.array([1, 77, 77, 4, 90]))
    shared.validate(caption_count=9, image_count=100)


def test_a_pair_without_a_role_column_cannot_repeat_its_caption() -> None:
    repeated = dataclasses.replace(with_roles(), role=None)
    with pytest.raises(IntegrityError, match="unique and ascending"):
        repeated.validate(caption_count=9, image_count=100)


def test_pair_roles_caption_order_and_lengths_are_checked() -> None:
    bad_role = dataclasses.replace(with_roles(), role=np.array([1, 2, 3, 1, 2], dtype=np.int8))
    with pytest.raises(IntegrityError, match="role"):
        bad_role.validate(caption_count=9, image_count=100)
    unordered = dataclasses.replace(
        with_roles(), caption_row=np.array([1, 3, 1, 4, 4], dtype=np.int32)
    )
    with pytest.raises(IntegrityError, match="ascending"):
        unordered.validate(caption_count=9, image_count=100)
    short = dataclasses.replace(with_roles(), role=np.array([1, 2], dtype=np.int8))
    with pytest.raises(IntegrityError, match="different lengths"):
        short.validate(caption_count=9, image_count=100)
    with pytest.raises(IntegrityError, match="outside the method's image index"):
        with_roles().validate(caption_count=9, image_count=90)


def test_subset_keeps_the_role_column_and_a_pair_without_one_stays_without() -> None:
    chosen = with_roles().subset(np.array([True, False, True, False, True]))
    assert chosen.role is not None and chosen.role.tolist() == [1, 2, 2]
    assert chosen.caption_row.tolist() == [1, 3, 4] and chosen.role.dtype == np.int8
    by_position = with_roles().subset(np.array([4, 0]))
    assert by_position.role.tolist() == [2, 1] and by_position.image_row.tolist() == [90, 1]
    assert pairs().subset(np.array([True, False, False, False])).role is None


def test_pairs_round_trip_and_validation(tmp_path) -> None:
    pairs = Pairs.from_assignment(
        np.array([3, -1, 0, 2]), np.array([0, -1, 1, 0]), np.array([1.0, np.nan, 0.9, 0.8])
    )
    assert pairs.caption_row.tolist() == [0, 2, 3]
    pairs.save(tmp_path / "pairs.npz")
    loaded = Pairs.load(tmp_path / "pairs.npz")
    np.testing.assert_array_equal(loaded.image_row, pairs.image_row)
    loaded.validate(4, 4)
    with pytest.raises(IntegrityError):
        loaded.validate(4, 3)
