"""Features of renders: one encoder job per set of pictures, keyed by their content hashes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import ModelsConfig
from caption_curation.data.feature_store import FEATURE_MAP_DTYPE
from caption_curation.encoders import cache as encoder_cache
from caption_curation.encoders import clip as clip_encoder
from caption_curation.encoders import siglip as siglip_encoder
from caption_curation.render.bank import ARRAYS
from caption_curation.render.encode import open_bank, picture_encoder
from caption_curation.utils.integrity import ordered_strings_sha256

MODELS = ModelsConfig()


class FakeEncoders:
    """Stands in for the two image encoders (one cache directory per call, as the real ones)
    and records what each call was asked."""

    def __init__(self, directory: Path) -> None:
        self.directory, self.calls = directory, []

    def _write(self, name: str, paths, shape, dtype=FEATURE_MAP_DTYPE) -> Path:
        directory = self.directory / f"cache{len(self.calls)}"
        directory.mkdir(exist_ok=True)
        values = np.stack([np.full(shape, float(Path(path).stem), dtype) for path in paths])
        np.save(directory / f"{name}.npy", values)
        return directory / f"{name}.npy"

    def clip(self, paths, *, job, models, root, device):
        self.calls.append(("clip", list(paths), job))
        return {
            "clip_tokens": self._write("tokens", paths, (3, 2)),
            "clip_global": self._write("global", paths, (2,)),
        }

    def siglip(self, texts, paths, *, job, models, root, device):
        assert texts == []
        self.calls.append(("siglip", list(paths), job))
        return {"siglip_image": self._write("siglip", paths, (4,), np.float32)}  # a vector


@pytest.fixture
def fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeEncoders:
    fake = FakeEncoders(tmp_path)
    monkeypatch.setattr(clip_encoder, "encode_clip_images", fake.clip)
    monkeypatch.setattr(siglip_encoder, "encode_siglip", fake.siglip)
    return fake


def test_the_two_encoder_jobs_are_keyed_by_the_content_hashes_in_order(
    tmp_path: Path, fakes: FakeEncoders
) -> None:
    encode = picture_encoder(MODELS, tmp_path, "cpu")
    pictures = [tmp_path / "1.jpg", tmp_path / "2.jpg", tmp_path / "3.jpg"]
    files = encode(pictures, ["h1", "h2", "h3"])
    assert [call[0] for call in fakes.calls] == ["clip", "siglip"]
    assert fakes.calls[0][1] == [str(path) for path in pictures]
    digest = ordered_strings_sha256(["h1", "h2", "h3"])
    assert fakes.calls[0][2] == encoder_cache.image_job("clip_images", MODELS, 3, digest)
    assert fakes.calls[1][2] == encoder_cache.image_job("siglip", MODELS, 3, digest)
    # the same pictures give the same jobs wherever their files are: the encoder cache is found
    elsewhere = [tmp_path / "x" / f"{n}.jpg" for n in (1, 2, 3)]
    encode(elsewhere, ["h1", "h2", "h3"])
    assert fakes.calls[2][2] == fakes.calls[0][2] and fakes.calls[3][2] == fakes.calls[1][2]
    assert set(files) == set(ARRAYS)
    for name in ARRAYS:
        assert files[name].is_file()
    assert np.load(files["clip_patches"]).dtype == FEATURE_MAP_DTYPE  # float16 maps
    assert np.load(files["siglip_image"]).dtype == np.float32  # float32 vector


def test_a_bank_opened_for_models_is_tagged_with_their_encoders(tmp_path: Path) -> None:
    bank = open_bank(tmp_path / "bank", MODELS)
    assert bank.identity == {
        "clip": [MODELS.clip_id, MODELS.clip_revision],
        "siglip": [MODELS.siglip_id, MODELS.siglip_revision],
    }
