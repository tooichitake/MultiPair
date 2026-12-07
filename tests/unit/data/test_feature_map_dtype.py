"""Readers of the CLIP feature maps take float16 (the storage dtype since 2026-11-04) and float32
(caches and stores written before it) alike, and compute in float32 or float64.

Every consumer is given the same rows twice, once stored as float32 and once rounded to float16 and
stored as float16, and must give the numbers of the float32 values of the rounded rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.data.datasets import PairFeatureDataset
from caption_curation.data.direct import DirectLoader
from caption_curation.data.feature_store import FEATURE_MAP_DTYPE, RowArray
from caption_curation.data.prefetch import to_device
from caption_curation.metrics.feature_distribution import feature_moments
from caption_curation.metrics.output_quality import clip_scores_with_encoder
from caption_curation.training.pcmnet_loss_weights import pair_dot

IMAGES, CAPTIONS = 6, 9


def stored(path: Path, values: np.ndarray, dtype) -> np.ndarray:
    """``values`` saved as ``dtype`` and mapped read-only, as every feature bank is read."""
    np.save(path, values.astype(dtype))
    return np.load(path, mmap_mode="r")


@pytest.fixture
def rounded() -> dict[str, np.ndarray]:
    """The maps as the float16 rule stores them, and the float32 numbers of those rounded rows."""
    rng = np.random.default_rng(0)
    patches = (3.0 * rng.standard_normal((IMAGES, 49, 768))).astype(np.float32)
    globals_ = (5.0 * rng.standard_normal((IMAGES, 512))).astype(np.float32)
    half = {"patches": patches.astype(FEATURE_MAP_DTYPE), "globals": globals_.astype(np.float16)}
    assert np.abs(half["patches"].astype(np.float32) - patches).max() > 0  # the rounding is real
    return {
        **half,
        "patches32": half["patches"].astype(np.float32),
        "globals32": half["globals"].astype(np.float32),
    }


def pair_dataset(tmp_path: Path, rounded: dict[str, np.ndarray]) -> PairFeatureDataset:
    rng = np.random.default_rng(1)
    inputs = rng.integers(0, 50, (CAPTIONS, 20))
    targets = rng.integers(-1, 50, (CAPTIONS, 20))
    return PairFeatureDataset.build(
        image_patches=RowArray.of(stored(tmp_path / "patches.npy", rounded["patches"], np.float16)),
        image_global=RowArray.of(stored(tmp_path / "globals.npy", rounded["globals"], np.float16)),
        input_ids=RowArray.of(stored(tmp_path / "inputs.npy", inputs, inputs.dtype)),
        target_ids=RowArray.of(stored(tmp_path / "targets.npy", targets, targets.dtype)),
        image_rows=np.array([5, 0, 3, 3, 1, 4, 2, 0]),
        caption_rows=np.arange(8),
        scores=np.linspace(1, 4, 8),
    )


def test_float16_rows_reach_the_model_as_the_float32_numbers_of_the_stored_values(
    tmp_path: Path, rounded: dict[str, np.ndarray]
) -> None:
    dataset = pair_dataset(tmp_path, rounded)
    item = dataset[2]
    assert item["image_patches"].dtype == np.float16 and item["image_global"].dtype == np.float16
    permutation = np.array([3, 1, 4, 0, 5, 7, 2, 6])
    with DirectLoader(dataset, batch_size=4, threads=2, prefetch_batches=2) as loader:
        batches = list(loader.window(permutation))
    rows = np.array([5, 0, 3, 3, 1, 4, 2, 0])[permutation]
    for position, batch in enumerate(batches):
        assert batch["image_patches"].dtype == torch.float16  # as stored
        device_batch = to_device(batch, "cpu")  # the one conversion every training batch passes
        assert device_batch["image_patches"].dtype == torch.float32
        assert device_batch["image_global"].dtype == torch.float32
        chosen = rows[4 * position : 4 * position + 4]
        np.testing.assert_array_equal(
            device_batch["image_patches"].numpy(), rounded["patches32"][chosen]
        )
        np.testing.assert_array_equal(
            device_batch["image_global"].numpy(), rounded["globals32"][chosen]
        )


def test_evaluation_rows_are_float16_and_decode_after_the_same_conversion(
    tmp_path: Path, rounded: dict[str, np.ndarray]
) -> None:
    patches = RowArray.of(stored(tmp_path / "p.npy", rounded["patches"], np.float16))
    globals_ = RowArray.of(stored(tmp_path / "g.npy", rounded["globals"], np.float16))
    rows = np.array([4, 1])
    batch = to_device(
        {
            "image_patches": torch.from_numpy(patches.take(rows)),
            "image_global": torch.from_numpy(globals_.take(rows)),
        },
        "cpu",
    )
    np.testing.assert_array_equal(batch["image_patches"].numpy(), rounded["patches32"][[4, 1]])
    assert batch["image_global"].dtype == torch.float32


def test_the_pair_loss_dot_products_cast_the_stored_rows_first(
    tmp_path: Path, rounded: dict[str, np.ndarray]
) -> None:
    half = RowArray.of(stored(tmp_path / "h.npy", rounded["globals"], np.float16))
    full = RowArray.of(stored(tmp_path / "f.npy", rounded["globals32"], np.float32))
    left, right = np.array([0, 3, 3, 5]), np.array([1, 3, 0, 2])
    got = pair_dot(half, left, half, right)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, pair_dot(full, left, full, right))  # bit for bit
    cosine = pair_dot(half, left, half, right, dtype=np.float64, cosine=True)
    assert cosine.dtype == np.float64 and np.all(np.abs(cosine) <= 1 + 1e-12)
    np.testing.assert_array_equal(
        cosine, pair_dot(full, left, full, right, dtype=np.float64, cosine=True)
    )


def test_the_data_metrics_see_float16_features_as_float64(
    tmp_path: Path, rounded: dict[str, np.ndarray]
) -> None:
    half = RowArray.of(stored(tmp_path / "h.npy", rounded["globals"], np.float16))
    full = rounded["globals32"]
    got, reference = feature_moments(half), feature_moments(full)
    assert got.mean.dtype == np.float64 and got.covariance.dtype == np.float64
    np.testing.assert_array_equal(got.gram, reference.gram)
    rows = np.array([5, 1, 1, 0])  # a pair-weighted multiset of images
    np.testing.assert_array_equal(
        feature_moments(half, rows).mean, feature_moments(full, rows).mean
    )


def test_clip_score_features_of_either_dtype_give_the_same_scores(rounded) -> None:
    captions = ["a dog", "a cat", "a kite", "a boat", "a bus", "a tree"]

    def encode(texts):
        return np.random.default_rng(len(texts)).standard_normal((len(texts), 512))

    half = rounded["globals"][:, :]
    full = rounded["globals32"]
    got = clip_scores_with_encoder(captions, half, encode, batch_size=4)
    reference = clip_scores_with_encoder(captions, full, encode, batch_size=4)
    assert got.per_image["cosine"].dtype == np.float32
    np.testing.assert_array_equal(got.per_image["clipscore"], reference.per_image["clipscore"])
