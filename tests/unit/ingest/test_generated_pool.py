"""The generated initial pool of stage 01: its identity key, its directory and its image rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from caption_curation.generation import runner
from caption_curation.ingest.initial_pool import generated_initial_pool
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import hash_json, read_json
from fakes.generation import plain_execution, sd14_initial_settings

CAPTIONS = [{"caption_id": f"c{index}", "text": f"caption {index}"} for index in range(3)]


def drawn(requests) -> SimpleNamespace:
    images = [
        {
            "caption_id": request.caption_id,
            "image_id": f"i-{request.caption_id}",
            "path": f"pool/{request.caption_id}.png",
            "sha256": "0" * 64,
            "source_namespace": "ns",
            "source_key": request.caption_id,
            "source_version": "v",
        }
        for request in reversed(requests)
    ]
    return SimpleNamespace(exhausted_caption_ids=[], pending=0, images=images)


def build(tmp_path, monkeypatch, captions=CAPTIONS, **settings_changes):
    monkeypatch.setattr(runner, "generate_images", lambda requests, *_, **__: drawn(requests))
    return generated_initial_pool(
        captions,
        directory=tmp_path / "pool",
        source_profile="tiny",
        settings=sd14_initial_settings(**settings_changes),
        execution=plain_execution(),
        root=tmp_path,
        cache_dir=tmp_path / "cache",
    )


def test_rows_follow_the_caption_order_and_the_identity_key_is_fixed(tmp_path, monkeypatch):
    rows = build(tmp_path, monkeypatch)
    assert [row["caption_row"] for row in rows] == [0, 1, 2]
    assert [row["image_id"] for row in rows] == ["i-c0", "i-c1", "i-c2"]
    settings = sd14_initial_settings()
    expected = hash_json(
        {
            "source": "tiny",
            "settings": settings.__dict__,
            "captions": [row["caption_id"] for row in CAPTIONS],
        }
    )[:24]
    assert read_json(tmp_path / "pool" / "pool-identity.json")["key"] == expected


def test_a_pool_made_from_other_settings_or_captions_is_refused(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    build(tmp_path, monkeypatch)  # the same pool is read again
    with pytest.raises(IntegrityError, match="other settings or captions"):
        build(tmp_path, monkeypatch, captions=CAPTIONS[:2])
    with pytest.raises(IntegrityError, match="other settings or captions"):
        build(tmp_path, monkeypatch, guidance_scale=3.0)
