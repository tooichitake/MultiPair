"""Gate R: the bytes of an arm's own renders are hashed again, not those of the whole bank."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.render.bank import RenderBank
from caption_curation.utils.integrity import IntegrityError
from fakes.renders import caption_lists, fake_chunk, picture_bytes

IDS, TEXTS = caption_lists(40)


def bank_with(tmp_path: Path, rows: list[int]) -> RenderBank:
    bank = RenderBank(tmp_path / "bank")
    columns, files, pictures = fake_chunk(tmp_path, rows, IDS, TEXTS, "a")
    bank.append(columns, files, pictures)
    return bank


def corrupt(bank: RenderBank, row: int) -> None:
    bank.image_path(row).unlink()
    bank.image_path(row).write_bytes(picture_bytes("another picture"))


def test_only_the_asked_renders_are_drawn_from_and_all_of_them_are_checked(tmp_path: Path) -> None:
    bank = bank_with(tmp_path, list(range(30)))
    assert bank.verify_pictures(sample=100, caption_rows=[4, 5, 6]) == 3  # fewer than the sample
    assert bank.verify_pictures(sample=2, caption_rows=[4, 5, 6]) == 2
    assert bank.verify_pictures(sample=100) == 30  # the default is the whole bank
    assert bank.verify_pictures(sample=100, caption_rows=[]) == 0


def test_a_corrupt_picture_outside_the_asked_set_is_not_the_arms_concern(tmp_path: Path) -> None:
    bank = bank_with(tmp_path, list(range(30)))
    corrupt(bank, 20)
    assert bank.verify_pictures(sample=100, caption_rows=[0, 1, 2, 3]) == 4
    with pytest.raises(IntegrityError, match="differs from the hash"):
        bank.verify_pictures(sample=100, caption_rows=[0, 20])  # inside the set: found
    with pytest.raises(IntegrityError, match="differs from the hash"):
        bank.verify_pictures(sample=100)  # the whole bank holds it too


def test_the_draw_is_seeded_and_a_row_without_a_render_is_refused(tmp_path: Path) -> None:
    bank = bank_with(tmp_path, list(range(30)))
    corrupt(bank, 9)
    rows = list(range(30))
    outcomes = []
    for _ in range(2):
        try:
            bank.verify_pictures(sample=5, caption_rows=rows, seed=3)
            outcomes.append("passed")
        except IntegrityError:
            outcomes.append("found")
    assert outcomes[0] == outcomes[1]  # the same seed draws the same renders
    with pytest.raises(KeyError, match="render in the bank"):
        bank.verify_pictures(caption_rows=[0, 31])
    assert np.array_equal(bank.rows_of([31]), [-1])
