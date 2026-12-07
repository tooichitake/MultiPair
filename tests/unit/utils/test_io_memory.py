"""Hard links, uncached image reads, the chunked array writer and the encoder-cache check."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import link_or_copy
from caption_curation.utils.memory import open_image_uncached
from caption_curation.utils.resume import ChunkedArrayWriter


def test_link_or_copy_shares_the_inode(tmp_path):
    source = tmp_path / "a.bin"
    source.write_bytes(b"abc")
    link_or_copy(source, tmp_path / "b.bin")
    assert os.stat(source).st_ino == os.stat(tmp_path / "b.bin").st_ino


def test_an_uncached_read_decodes_the_same_pixels_as_a_plain_open(tmp_path):
    path = tmp_path / "x.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8)).save(path)
    with open_image_uncached(path) as fast, Image.open(path) as plain:
        np.testing.assert_array_equal(np.asarray(fast.convert("RGB")), np.asarray(plain))


def test_a_committed_chunked_array_resumes_and_a_rewind_takes_rows_back(tmp_path):
    writer = ChunkedArrayWriter(tmp_path / "a.npy", (8, 3), np.float32)
    writer.write(0, np.ones((4, 3), np.float32))
    writer.commit()
    resumed = ChunkedArrayWriter(tmp_path / "a.npy", (8, 3), np.float32)
    assert resumed.rows_done == 4
    resumed.rewind(2)  # another writer's cursor is behind this one's
    assert resumed.rows_done == 2
    resumed.write(2, np.full((2, 3), 2, np.float32))
    resumed.commit()
    array = np.load(tmp_path / "a.npy", mmap_mode="r")
    assert array[:2].min() == 1 and array[2:4].min() == 2
    with pytest.raises(IntegrityError):
        resumed.rewind(5)


def test_a_watchdog_session_shorter_than_its_first_check_still_records_a_peak():
    from caption_curation.utils.memory import MemoryWatchdog

    with MemoryWatchdog(interval=60.0) as watchdog:
        pass
    assert watchdog.peak_pss_bytes > 0


def test_chunked_array_writer_continues_from_its_cursor(tmp_path: Path) -> None:
    writer = ChunkedArrayWriter(tmp_path / "values.npy", (6, 2), np.float32)
    writer.write(0, np.ones((2, 2)))
    writer.commit_every(3)  # 2 uncommitted rows < 3: no commit
    assert writer.rows_done == 0
    writer.write(2, np.ones((2, 2)))
    writer.commit_every(3)
    assert writer.rows_done == 4
    resumed = ChunkedArrayWriter(tmp_path / "values.npy", (6, 2), np.float32)
    assert resumed.rows_done == 4
    resumed.write(4, np.full((2, 2), 2.0))
    values = resumed.close()
    assert values[:4].sum() == 8 and values[4:].sum() == 8
