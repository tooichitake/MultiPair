"""Training datasets and the direct loader: batch contents, persisted order, equality with the
batches a ``DataLoader`` collates from the dataset, and that the reader threads are gone after it
closes (also on an early exit)."""

from __future__ import annotations

import collections
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from caption_curation.data.datasets import PairFeatureDataset
from caption_curation.data.direct import DirectLoader
from caption_curation.data.feature_store import RowArray, Segment
from caption_curation.data.prefetch import map_tensors, to_device


def memmap(path: Path, values: np.ndarray) -> np.ndarray:
    np.save(path, values)
    return np.load(path, mmap_mode="r")


def pair_dataset(tmp_path: Path, pairs: int = 12) -> tuple[PairFeatureDataset, dict]:
    rng = np.random.default_rng(0)
    images, captions = 6, 9
    # 49 x 768 float32 patch rows (147 KiB) are large rows: the direct loader reads them by file.
    patches = memmap(tmp_path / "patches.npy", rng.standard_normal((images, 49, 768), "f4"))
    globals_ = memmap(tmp_path / "globals.npy", rng.standard_normal((images, 512), "f4"))
    inputs = memmap(tmp_path / "inputs.npy", rng.integers(0, 50, (captions, 20)))
    targets = memmap(tmp_path / "targets.npy", rng.integers(-1, 50, (captions, 20)))
    columns = {
        "image_rows": rng.integers(0, images, pairs),
        "caption_rows": rng.permutation(captions)[: min(pairs, captions)].repeat(2)[:pairs],
        "scores": rng.uniform(1, 4, pairs),
    }
    dataset = PairFeatureDataset.build(
        image_patches=RowArray([Segment(patches, 0, 3), Segment(patches, 3, images)]),
        image_global=RowArray.of(globals_),
        input_ids=RowArray.of(inputs),
        target_ids=RowArray.of(targets),
        **columns,
    )
    arrays = {"patches": patches, "globals": globals_, "inputs": inputs, "targets": targets}
    return dataset, {**arrays, **columns}


def test_pair_items_hold_exactly_the_gathered_rows(tmp_path: Path) -> None:
    dataset, data = pair_dataset(tmp_path)
    batch = [dataset[index] for index in [5, 0, 3, 3]]
    for position, index in enumerate([5, 0, 3, 3]):
        item = batch[position]
        assert set(item) == {
            "image_patches",
            "image_global",
            "input_ids",
            "target_ids",
            "loss_weights",
        }
        image, caption = data["image_rows"][index], data["caption_rows"][index]
        np.testing.assert_array_equal(item["image_patches"], data["patches"][image])
        np.testing.assert_array_equal(item["image_global"], data["globals"][image])
        np.testing.assert_array_equal(item["input_ids"], data["inputs"][caption])
        np.testing.assert_array_equal(item["target_ids"], data["targets"][caption])
        assert item["loss_weights"] == data["scores"][index]


def reader_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("row-reader") and t.is_alive()]


def test_direct_loader_reads_the_large_rows_through_files_and_closes_on_an_early_exit(
    tmp_path: Path,
) -> None:
    dataset, data = pair_dataset(tmp_path)
    with (
        pytest.raises(KeyboardInterrupt),
        DirectLoader(dataset, batch_size=4, threads=2, prefetch_batches=3) as loader,
    ):
        assert loader.fields[0].large and not loader.fields[1].large
        descriptors = list(loader._fds.values())
        for batch in loader.window(np.arange(12)):
            np.testing.assert_array_equal(
                batch["image_patches"].numpy(), data["patches"][data["image_rows"][:4]]
            )
            raise KeyboardInterrupt
    assert reader_threads() == []
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_map_tensors_keeps_container_types_and_to_device_casts() -> None:
    state = collections.OrderedDict(
        weight=torch.ones(2, dtype=torch.float64), nested={"steps": [torch.tensor([1])]}, note="x"
    )
    copied = map_tensors(state, lambda _, value: value.clone())
    assert type(copied) is collections.OrderedDict and copied["note"] == "x"
    assert isinstance(copied["nested"]["steps"], list)
    batch = to_device(
        {"input_ids": torch.zeros(2, dtype=torch.int32), "loss_weights": torch.zeros(2).double()},
        "cpu",
    )
    assert batch["input_ids"].dtype == torch.long and batch["loss_weights"].dtype == torch.float32


def collated(dataset: PairFeatureDataset, indices: np.ndarray) -> dict[str, torch.Tensor]:
    """The batch a ``DataLoader`` collates for ``indices``."""
    return default_collate([dataset[int(index)] for index in indices])


def test_direct_loader_delivers_the_collated_batches_of_the_dataset(tmp_path: Path) -> None:
    """The batches of a window, resumed or not, are the dataset's rows in the permutation's order:
    every field, dtype and shape equals what a ``DataLoader`` would collate."""
    dataset, _ = pair_dataset(tmp_path, pairs=18)
    rng = np.random.default_rng(7)
    with DirectLoader(dataset, batch_size=6, threads=4, prefetch_batches=3) as loader:
        for start_batch in (0, 0, 1, 2):
            permutation = rng.permutation(18)
            batches = list(loader.window(permutation, start_batch=start_batch))
            assert len(batches) == 3 - start_batch
            for number, batch in enumerate(batches, start=start_batch):
                want = collated(dataset, permutation[6 * number : 6 * number + 6])
                assert set(batch) == set(want)
                for name in want:
                    assert batch[name].dtype == want[name].dtype, name
                    assert batch[name].shape == want[name].shape, name
                    assert torch.equal(batch[name], want[name]), name
    assert reader_threads() == []
