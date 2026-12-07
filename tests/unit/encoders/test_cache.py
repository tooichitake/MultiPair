"""The encoder cache: job keys and the ready marker."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from caption_curation.config import ModelsConfig
from caption_curation.encoders.cache import EncodingJob, image_job, text_job
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import hash_json


def test_encoding_job_key_and_record_are_unchanged() -> None:
    job = EncodingJob("clip_images", "openai/clip", "abc", image_count=3, pixels_order_sha256="x")
    assert EncodingJob.images("clip_images", "openai/clip", "abc", 3, "x") == job
    assert job.to_dict() == job.__dict__ and list(job.to_dict()) == list(job.__dict__)
    assert job.key == "r18-" + hash_json(job.__dict__)[:40]
    text = EncodingJob.texts("sbert_text", "minilm", "rev", 5, "digest")
    assert text == EncodingJob("sbert_text", "minilm", "rev", 5, "digest")
    assert dataclasses.asdict(text) == text.__dict__


def test_the_job_helpers_key_every_encoding_like_the_hand_built_jobs() -> None:
    """The encoder caches are found by the job key: the helpers must never change it."""
    models = ModelsConfig()
    clip, siglip = (
        (models.clip_id, models.clip_revision),
        (models.siglip_id, models.siglip_revision),
    )
    assert image_job("clip_images", models, 7, "p") == EncodingJob(
        "clip_images", *clip, image_count=7, pixels_order_sha256="p"
    )
    images = image_job("siglip", models, 7, "p")
    assert images == EncodingJob("siglip", *siglip, image_count=7, pixels_order_sha256="p")
    both = dataclasses.replace(images, text_count=5, text_order_sha256="t")  # the pool's job
    assert both == EncodingJob("siglip", *siglip, 5, "t", 7, "p")
    assert both.key == EncodingJob("siglip", *siglip, 5, "t", 7, "p").key
    assert text_job("clip_text", models, 5, "t") == EncodingJob("clip_text", *clip, 5, "t")
    assert text_job("sbert_text", models, 5, "t") == EncodingJob(
        "sbert_text", models.sbert_id, models.sbert_revision, 5, "t"
    )


def test_a_cache_marked_ready_without_its_arrays_is_refused(tmp_path):
    from caption_curation.encoders.cache import EncodingJob, find_cache
    from caption_curation.utils.io import write_json

    job = EncodingJob("siglip", "m", "r", image_count=1, pixels_order_sha256="p")
    directory = tmp_path / job.key
    directory.mkdir()
    write_json(directory / "ready.json", {"job": job.to_dict(), "arrays": {"x": "x.npy"}})
    with pytest.raises(IntegrityError, match="lacks"):
        find_cache(tmp_path, job)
    np.save(directory / "x.npy", np.zeros(1))
    assert find_cache(tmp_path, job) == directory
