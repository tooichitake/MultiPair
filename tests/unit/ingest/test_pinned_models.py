"""The SD1.4 snapshot is listed as needed for a profile whose arms redraw with it."""

from __future__ import annotations

from caption_curation.config import SD_14, load_config
from caption_curation.pinned_models import pinned_models
from caption_curation.registry import method_spec
from fakes.paths import REPOSITORY


def renderers_of(config) -> set[str]:
    specs = [method_spec(method) for method in config.training.methods]
    return {spec.pairing.renderer for spec in specs if spec.pairing is not None}


def sd14_row(config, renderers) -> dict | None:
    rows = pinned_models(config, ("pairing",), renderers)
    return next((row for row in rows if row["name"] == "sd14"), None)


def test_the_coco_profile_lists_the_sd14_snapshot_for_the_redraw_arm() -> None:
    config = load_config(REPOSITORY / "configs" / "coco.toml")
    renderers = renderers_of(config)
    assert SD_14 in renderers
    row = sd14_row(config, renderers)
    assert row is not None and row["needed"] and "pairing" in row["needed_by"]


def test_a_profile_without_the_redraw_arm_does_not_list_it() -> None:
    config = load_config(REPOSITORY / "configs" / "flickr30k.toml")
    renderers = renderers_of(config)
    assert SD_14 not in renderers
    assert sd14_row(config, renderers) is None
    assert sd14_row(config, ()) is None
