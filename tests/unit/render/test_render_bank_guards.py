"""The render bank guards its first chunk and its writer: the SigLIP2 vectors are checked even
when the bank has nothing to compare with, and a second process cannot append at the same time."""

from __future__ import annotations

import fcntl
from pathlib import Path

import numpy as np
import pytest

from caption_curation.render.bank import WRITER_LOCK, RenderBank
from caption_curation.utils.integrity import IntegrityError
from fakes.renders import caption_lists, fake_chunk

IDS, TEXTS = caption_lists(10)


def test_the_first_chunk_must_hold_float32_siglip_vectors_one_row_per_render(
    tmp_path: Path,
) -> None:
    bank = RenderBank(tmp_path / "bank")
    columns, files, pictures = fake_chunk(tmp_path, [0, 1], IDS, TEXTS, "a")
    np.save(files["siglip_image"], np.zeros((2, 4), np.float64))
    with pytest.raises(ValueError, match="siglip_image is float64"):
        bank.append(columns, files, pictures)
    np.save(files["siglip_image"], np.zeros((2, 4), np.float16))
    with pytest.raises(ValueError, match="float32 vector per render"):
        bank.append(columns, files, pictures)
    np.save(files["siglip_image"], np.zeros(2, np.float32))  # no width
    with pytest.raises(ValueError, match="one float32 vector per render"):
        bank.append(columns, files, pictures)
    np.save(files["clip_global"], np.zeros(2, np.float16))  # no feature row
    np.save(files["siglip_image"], np.zeros((2, 4), np.float32))
    with pytest.raises(ValueError, match="one feature row per render"):
        bank.append(columns, files, pictures)
    assert len(bank) == 0 and not (tmp_path / "bank" / "chunks").exists()  # nothing was written
    columns, files, pictures = fake_chunk(tmp_path, [0, 1], IDS, TEXTS, "b")
    bank.append(columns, files, pictures)  # a correct chunk is accepted
    assert len(bank) == 2


def test_a_second_writer_is_refused_while_one_appends_and_the_lock_is_released(
    tmp_path: Path,
) -> None:
    bank = RenderBank(tmp_path / "bank")
    columns, files, pictures = fake_chunk(tmp_path, [0], IDS, TEXTS, "a")
    (tmp_path / "bank").mkdir()
    with (tmp_path / "bank" / WRITER_LOCK).open("a") as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another writer holds the bank
        with pytest.raises(IntegrityError, match="Another process is appending"):
            bank.append(columns, files, pictures)
        assert len(RenderBank(tmp_path / "bank")) == 0  # readers are not blocked, nothing written
        assert not (tmp_path / "bank" / "chunks").exists()
    bank.append(columns, files, pictures)  # the lock is gone with its holder
    columns, files, pictures = fake_chunk(tmp_path, [1], IDS, TEXTS, "b")
    bank.append(columns, files, pictures)  # and the bank's own lock is released after an append
    assert len(bank) == 2


def test_the_lock_is_released_when_an_append_fails(tmp_path: Path) -> None:
    bank = RenderBank(tmp_path / "bank")
    columns, files, pictures = fake_chunk(tmp_path, [0], IDS, TEXTS, "a")
    del columns["sha256"]
    with pytest.raises(ValueError, match="sha256"):
        bank.append(columns, files, pictures)
    columns, files, pictures = fake_chunk(tmp_path, [0], IDS, TEXTS, "b")
    bank.append(columns, files, pictures)
    assert len(bank) == 1
