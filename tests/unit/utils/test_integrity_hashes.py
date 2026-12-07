"""``int64_sha256`` is the one hash of integer row sets and token ids: the stored token index and
the render-row identities of the pairing stage depend on these exact bytes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from caption_curation.utils.integrity import (
    IntegrityError,
    WarningLog,
    fingerprint,
    int64_sha256,
    require,
    warn_if_differs,
)
from caption_curation.utils.io import read_jsonl


def reference(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


@pytest.mark.parametrize(
    "values",
    [
        [],
        [3, 1, 2],
        (7, 0, 9),
        np.array([5, 6, 7], dtype=np.int32),
        np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::2],  # not contiguous
    ],
)
def test_int64_sha256_hashes_the_c_ordered_little_endian_int64_bytes(values) -> None:
    assert int64_sha256(values) == reference(values)


def test_the_hash_depends_on_the_order_of_the_values() -> None:
    assert int64_sha256([1, 2, 3]) != int64_sha256([3, 2, 1])


def test_identity_differences_warn_and_corruption_stops(tmp_path: Path) -> None:
    WarningLog.bind(tmp_path / "warnings.jsonl")
    try:
        assert warn_if_differs("configuration", "a", "a")
        assert not warn_if_differs("configuration", "a", "b", message="changed")
    finally:
        WarningLog.bind(None)
    [record] = read_jsonl(tmp_path / "warnings.jsonl")
    assert record["kind"] == "configuration" and record["message"] == "changed"
    with pytest.raises(IntegrityError) as error:
        require(False, "broken", repair="do this")
    assert error.value.repair == "do this"


def test_fingerprint_ignores_ctime(tmp_path: Path) -> None:
    path = tmp_path / "bank.npy"
    path.write_bytes(b"x" * 64)
    before = fingerprint(path)
    (tmp_path / "link.npy").hardlink_to(path)  # changes ctime only
    assert fingerprint(path) == before
