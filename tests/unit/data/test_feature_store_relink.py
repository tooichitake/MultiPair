"""A store rebuilt in place over another file must read the new file, not the old hard link."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caption_curation.data.feature_store import FeatureStore


def test_a_store_rebuilt_over_another_file_reads_the_new_file(tmp_path: Path) -> None:
    first, second = tmp_path / "cache_a" / "x.npy", tmp_path / "cache_b" / "x.npy"
    for path, value in ((first, 1.0), (second, 2.0)):
        path.parent.mkdir(parents=True)
        np.save(path, np.full((4, 3), value, dtype=np.float32))
    directory = tmp_path / "store"
    store = FeatureStore(directory)
    store.add("x", first)
    store.save()
    store = FeatureStore(directory)
    store.add("x", second)
    store.save()
    assert (FeatureStore.open(directory)["x"][:] == 2.0).all()
    assert (np.load(first) == 1.0).all()  # the encoder cache keeps the old data
