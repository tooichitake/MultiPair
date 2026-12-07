"""Deterministic CPU stand-ins for the pinned models of the pipeline (tiny-project tests only).

- encoders: bag-of-words text vectors; an image's vector is its caption's vector plus noise, so
  retrieval and round-trip scores behave like the real front end. The CLIP maps are float16 as the
  real encoder writes them (``FEATURE_MAP_DTYPE``). Every fake writes a completed cache in the real
  layout (``<feature cache>/<job key>/ready.json``), so the real ``find_cache`` finds it again,
  also from a notebook kernel;
- the judge (``VLMEngine.for_audit``): ``FakeJudge``, which returns a schema-valid Alignment
  verdict for every pair (``fakes.vlm.alignment_verdict``) under the registered judge contract;
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from caption_curation.audit.judges import judge_contract
from caption_curation.config import AuditConfig, ModelsConfig
from caption_curation.data.feature_store import FEATURE_MAP_DTYPE
from caption_curation.encoders import cache as encoder_cache
from caption_curation.encoders import clip as clip_encoder
from caption_curation.encoders import sbert as sbert_encoder
from caption_curation.encoders import siglip as siglip_encoder
from caption_curation.encoders.cache import EncodingJob
from caption_curation.utils.arrays import normalize_rows
from caption_curation.utils.memory import MemoryWatchdog
from caption_curation.vlm.engine import validate_rows
from fakes.vlm import alignment_verdict


def _seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(parts).encode()).digest()[:8], "big")


def text_vectors(texts: Sequence[str], dimension: int) -> np.ndarray:
    rows = []
    for text in texts:
        vector = np.zeros(dimension)
        for word in text.lower().split():
            vector += np.random.default_rng(_seed("word", word)).standard_normal(dimension)
        rows.append(vector)
    return normalize_rows(np.asarray(rows))


def image_vectors(paths: Sequence[str], dimension: int, captions: dict[str, str]) -> np.ndarray:
    """Pictures named in ``captions`` (file name -> the caption they were drawn for: the pool
    pictures, and renders when a test adds them) get their caption's vector plus noise; any other
    picture is noise."""
    rows = []
    for path in paths:
        noise = np.random.default_rng(_seed("image", Path(path).name)).standard_normal(dimension)
        text = captions.get(Path(path).name)
        base = text_vectors([text], dimension)[0] * np.sqrt(dimension) if text else 0.0
        rows.append(base + 0.6 * noise)
    return normalize_rows(np.asarray(rows))


class FakeEncoders:
    """Replacements for ``encode_siglip`` / ``encode_sbert`` / ``encode_clip_*``."""

    def __init__(self, captions: dict[str, str]) -> None:
        self.captions = captions  # image file name -> the caption it was drawn for
        self.calls: list[str] = []

    def _directory(self, root: Path, models: ModelsConfig, job: EncodingJob) -> Path | None:
        if encoder_cache.find_cache(root / models.feature_cache_directory, job) is not None:
            return None
        directory = root / models.feature_cache_directory / job.key
        directory.mkdir(parents=True, exist_ok=True)
        self.calls.append(job.kind)
        return directory

    def _cached(self, root: Path, models: ModelsConfig, job: EncodingJob) -> dict[str, Path]:
        cache = encoder_cache.find_cache(root / models.feature_cache_directory, job)
        return encoder_cache.cached_arrays(cache)

    def siglip(
        self,
        texts: Sequence[str],
        image_paths: Sequence[str],
        *,
        job: EncodingJob,
        models: ModelsConfig,
        root: Path,
        device: str,
    ) -> dict[str, Path]:
        directory = self._directory(root, models, job)
        if directory is None:
            return self._cached(root, models, job)
        arrays = {}
        if texts:
            arrays["siglip_text"] = directory / "siglip_text.npy"
            np.save(arrays["siglip_text"], text_vectors(texts, 768))
        if image_paths:
            arrays["siglip_image"] = directory / "siglip_image.npy"
            np.save(arrays["siglip_image"], image_vectors(image_paths, 768, self.captions))
        return encoder_cache.finish_encoding(directory, job, arrays, {"fake": True})

    def sbert(
        self,
        texts: Sequence[str],
        *,
        job: EncodingJob,
        models: ModelsConfig,
        root: Path,
        device: str,
    ) -> dict[str, Path]:
        directory = self._directory(root, models, job)
        if directory is None:
            return self._cached(root, models, job)
        np.save(directory / "sbert_text.npy", text_vectors(texts, 384))
        return encoder_cache.finish_encoding(
            directory, job, {"sbert_text": directory / "sbert_text.npy"}, {"fake": True}
        )

    def clip_text(
        self,
        texts: Sequence[str],
        *,
        job: EncodingJob,
        models: ModelsConfig,
        root: Path,
        device: str,
    ) -> dict[str, Path]:
        directory = self._directory(root, models, job)
        if directory is None:
            return self._cached(root, models, job)
        np.save(directory / "clip_text.npy", text_vectors(texts, 512))
        return encoder_cache.finish_encoding(
            directory, job, {"clip_text": directory / "clip_text.npy"}, {"fake": True}
        )

    def clip_images(
        self,
        image_paths: Sequence[str],
        *,
        job: EncodingJob,
        models: ModelsConfig,
        root: Path,
        device: str,
    ) -> dict[str, Path]:
        directory = self._directory(root, models, job)
        if directory is None:
            return self._cached(root, models, job)
        rng = np.random.default_rng(_seed("clip", job.key))
        count = len(image_paths)
        globals_ = 8.0 * image_vectors(image_paths, 512, self.captions)
        arrays = {  # the maps in the storage dtype of the real encoder, the head in float32
            "clip_tokens": rng.standard_normal((count, 49, 768)).astype(FEATURE_MAP_DTYPE),
            "clip_global": globals_.astype(FEATURE_MAP_DTYPE),
            "clip_ln_weight": np.ones(768, dtype=np.float32),
            "clip_ln_bias": np.zeros(768, dtype=np.float32),
            "clip_projection": (rng.standard_normal((768, 512)) / np.sqrt(768)).astype(np.float32),
        }
        paths = {}
        for name, values in arrays.items():
            paths[name] = directory / f"{name}.npy"
            np.save(paths[name], values)
        return encoder_cache.finish_encoding(directory, job, paths, {"fake": True})

    @staticmethod
    def clip_text_encoder(models: ModelsConfig, root: Path, device: str):
        """Stands for ``ClipTextEncoder``, the CLIP text path of stage 06 (CLIPScore and the
        reference side of the extended metrics): the vectors of the fake text path."""
        return lambda texts: text_vectors(texts, 512)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(clip_encoder, "ClipTextEncoder", self.clip_text_encoder)
        monkeypatch.setattr(siglip_encoder, "encode_siglip", self.siglip)
        monkeypatch.setattr(sbert_encoder, "encode_sbert", self.sbert)
        monkeypatch.setattr(clip_encoder, "encode_clip_text", self.clip_text)
        monkeypatch.setattr(clip_encoder, "encode_clip_images", self.clip_images)


class FakeJudge:
    """``VLMEngine.for_audit`` stand-in: the registered judge contract of ``[audit]`` and a
    schema-valid Alignment verdict per pair (or ``judge_fn(row)``); also its own context manager.
    ``judged`` holds the key of every row ``judge`` answered. Its constructor takes the arguments
    of ``VLMEngine.for_audit`` (and ``judge_fn``), so a renamed or removed keyword fails."""

    loads = 0

    def __init__(
        self,
        root: Path | None,
        config: AuditConfig,
        work_dir: Path | str,
        *,
        cache_directory: str = "models/huggingface",
        watchdog: MemoryWatchdog | None = None,
        judge_fn: Callable[[Mapping[str, Any]], str] | None = None,
    ) -> None:
        self.judge_fn = judge_fn or alignment_verdict
        self.judged: list[str] = []
        self.judge_contract = judge_contract(config.judge_options)
        FakeJudge.loads += 1

    def judge(self, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
        validate_rows(rows)
        self.judged += [str(row["key"]) for row in rows]
        return [
            {
                "key": row["key"],
                "raw": self.judge_fn(row),
                "output_tokens": 1,
                "prompt_tokens": len(str(row["caption"]).split()),
                "finish_reason": "stop",
            }
            for row in rows
        ]

    def __enter__(self) -> FakeJudge:
        return self

    def __exit__(self, *_: object) -> None:
        return None
