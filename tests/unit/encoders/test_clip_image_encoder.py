"""The CLIP image encoder stores its feature maps as float16 and its
vectors and head as float32; a cache keeps one dtype per file, whatever interrupts it, and the
identity that selects a cache does not know the storage dtype.

The model and the pixel loader are CPU stand-ins; the writers, the cursor, the cache layout and the
evaluation-split store are the real ones.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caption_curation.config import ModelsConfig
from caption_curation.data.feature_store import CLIP_HEADS, FEATURE_MAP_DTYPE, FeatureStore
from caption_curation.data.tables import ImageTable
from caption_curation.encoders import cache as encoder_cache
from caption_curation.encoders import clip as clip_encoder
from caption_curation.stages.features_assignment import write_evaluation_store

MODELS = dataclasses.replace(ModelsConfig(), feature_cache_directory="features")
BATCH = 3  # images per forward pass of the stand-in model
COMMIT_EVERY = 3  # rows; one batch, so a crash loses at most the batch it happens in


def hidden_of(number: int) -> torch.Tensor:
    """The 50 x 768 transformer output of picture ``number`` (token 0 is the CLS token): values of
    a few units, so that float16 rounding changes most of them."""
    generator = torch.Generator().manual_seed(number)
    return 4.0 * torch.randn(50, 768, generator=generator)


class Projection:
    """``visual_projection``: an element-wise mix of two halves of the pooled vector, so that a row
    gives the same float32 numbers alone or in a batch (a matrix product would not)."""

    weight = torch.randn(512, 768, generator=torch.Generator().manual_seed(99))

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        return pooled[..., :512] * 0.75 - pooled[..., 256:] * 0.25


class FakeClip:
    """The parts of ``CLIPModel`` that ``encode_clip_images`` reads."""

    def __init__(self) -> None:
        self.visual_projection = Projection()
        self.vision_model = self
        self.post_layernorm = SimpleNamespace(weight=torch.ones(768), bias=torch.zeros(768))

    def __call__(self, pixel_values: torch.Tensor):
        hidden = torch.stack([hidden_of(int(number)) for number in pixel_values[:, 0]])
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=hidden[:, 0])


class CrashError(RuntimeError):
    pass


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The stand-in model and loader, installed; the loader raises after ``crash_after`` batches."""
    state = SimpleNamespace(crash_after=None, loads=0, starts=[])

    def load_clip(models, root, device):
        assert device == "cpu"
        state.loads += 1
        return FakeClip(), None

    def image_loader(paths, processor, *, batch_size, num_workers, start=0, kind="open_clip"):
        state.starts.append(start)

        def batches() -> Iterator[torch.Tensor]:
            for served, begin in enumerate(range(start, len(paths), batch_size)):
                if state.crash_after is not None and served >= state.crash_after:
                    raise CrashError("the machine went away")
                names = paths[begin : begin + batch_size]
                yield torch.tensor([[float(Path(name).stem)] for name in names])

        return batches()

    monkeypatch.setattr(clip_encoder, "load_clip", load_clip)
    monkeypatch.setattr(clip_encoder, "image_loader", image_loader)
    monkeypatch.setattr(clip_encoder, "CLIP_COMMIT_ROWS", COMMIT_EVERY)
    monkeypatch.setattr(clip_encoder, "IMAGE_BATCH_SIZE", BATCH)
    return state


def paths_of(numbers) -> list[str]:
    return [f"pictures/{number}.jpg" for number in numbers]


def job_of(paths: list[str], digest: str = "d" * 64) -> encoder_cache.EncodingJob:
    return encoder_cache.image_job("clip_images", MODELS, len(paths), digest)


def encode(root: Path, paths: list[str], digest: str = "d" * 64) -> dict[str, Path]:
    return clip_encoder.encode_clip_images(
        paths, job=job_of(paths, digest), models=MODELS, root=root, device="cpu"
    )


def expected_maps(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """What the encoder computes in float32, then the one cast of the write."""
    layer = Projection()
    tokens, globals_ = [], []
    for path in paths:
        hidden = hidden_of(int(Path(path).stem))
        tokens.append(hidden[1:].numpy())
        globals_.append(layer(hidden[0]).numpy())
    return np.stack(tokens), np.stack(globals_)


def test_the_encoder_writes_float16_maps_cast_once_from_the_float32_result(tmp_path, clip):
    paths = paths_of(range(7))  # batches of 3, 3 and 1
    arrays = encode(tmp_path, paths)
    tokens, globals_ = (
        np.load(arrays[name], mmap_mode="r") for name in ("clip_tokens", "clip_global")
    )
    assert tokens.dtype == globals_.dtype == FEATURE_MAP_DTYPE == np.float16
    assert tokens.shape == (7, 49, 768) and globals_.shape == (7, 512)
    wanted_tokens, wanted_globals = expected_maps(paths)
    assert wanted_tokens.dtype == np.float32  # the forward pass keeps its precision
    np.testing.assert_array_equal(tokens, wanted_tokens.astype(np.float16))  # bit for bit
    np.testing.assert_array_equal(globals_, wanted_globals.astype(np.float16))
    assert np.abs(tokens.astype(np.float32) - wanted_tokens).max() > 0  # the cast really rounds
    for name in CLIP_HEADS:  # the frozen head is not a feature map
        assert np.load(arrays[name]).dtype == np.float32
    ready = json.loads((arrays["clip_tokens"].parent / "ready.json").read_text())
    assert ready["metadata"]["storage_dtype"] == {
        "clip_tokens": "float16",
        "clip_global": "float16",
    }
    cursor = json.loads(arrays["clip_tokens"].with_suffix(".cursor.json").read_text())
    assert cursor["rows"] == 7 and cursor["dtype"] == "float16"


def test_the_job_identity_and_the_cache_name_do_not_know_the_storage_dtype(tmp_path, clip):
    job = encoder_cache.EncodingJob.images(
        "clip_images",
        "openai/clip-vit-base-patch32",
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        5000,
        "811b1567d8a4ce48edc24112c6c213dc0da290bfd2851b2dd0a55a508e115a19",
    )
    assert set(job.to_dict()) == {
        "kind",
        "model",
        "revision",
        "text_count",
        "text_order_sha256",
        "image_count",
        "pixels_order_sha256",
    }
    # the name of the COCO test cache that exists on disk, written when the maps were float32
    assert job.key == "r18-6a2f49429c3a33a3c644c1158d03d5cc795d4d15"
    paths = paths_of(range(4))
    arrays = encode(tmp_path, paths)
    assert arrays["clip_tokens"].parent.name == job_of(paths).key
    assert (
        encoder_cache.find_cache(tmp_path / "features", job_of(paths))
        == arrays["clip_tokens"].parent
    )


def test_an_interrupted_encoding_resumes_in_float16_and_equals_an_uninterrupted_one(tmp_path, clip):
    paths = paths_of(range(8))
    clip.crash_after = 2  # two whole batches are committed (6 rows), the third raises
    with pytest.raises(CrashError):
        encode(tmp_path / "interrupted", paths)
    directory = tmp_path / "interrupted" / "features" / job_of(paths).key
    assert not (directory / "ready.json").exists()
    for name in ("clip_tokens", "clip_global"):
        assert np.load(directory / f"{name}.npy", mmap_mode="r").dtype == np.float16
        cursor = json.loads((directory / f"{name}.cursor.json").read_text())
        assert cursor["rows"] == 6 and cursor["dtype"] == "float16"

    clip.crash_after, clip.starts = None, []
    resumed = encode(tmp_path / "interrupted", paths)
    assert clip.starts == [6]  # the first 6 pictures are not decoded again
    whole = encode(tmp_path / "whole", paths)
    for name in ("clip_tokens", "clip_global"):
        got, reference = np.load(resumed[name]), np.load(whole[name])
        assert got.dtype == reference.dtype == np.float16
        np.testing.assert_array_equal(got, reference)


def test_the_vectors_stay_float32(tmp_path):
    def blocks(start: int) -> Iterator[np.ndarray]:
        yield np.ones((2, 5), np.float32)

    path = encoder_cache.write_rows(tmp_path / "vectors.npy", (2, 5), blocks)
    assert np.load(path).dtype == np.float32


def eval_table(numbers) -> ImageTable:
    return ImageTable(
        [f"i{n}" for n in numbers],
        paths_of(numbers),
        [f"sha{n}" for n in numbers],
        np.arange(len(numbers), dtype=np.int64),
    )


def test_an_evaluation_split_is_stored_as_float16_maps(tmp_path, clip):
    table = eval_table(range(5))
    store = write_evaluation_store(
        table, tmp_path / "split", root=tmp_path, models=MODELS, device="cpu"
    )
    reopened = FeatureStore.open(tmp_path / "split")
    for name in ("clip_patches", "clip_global"):
        assert store.index["arrays"][name]["dtype"] == "float16"
        assert reopened[name].dtype == FEATURE_MAP_DTYPE
    wanted_tokens, wanted_globals = expected_maps(table.paths)
    np.testing.assert_array_equal(reopened["clip_patches"][:], wanted_tokens.astype(np.float16))
    np.testing.assert_array_equal(reopened["clip_global"][:], wanted_globals.astype(np.float16))
