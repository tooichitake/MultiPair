"""The GPT-2 snapshot of the second captioner is listed for a profile that trains it and for no
other: the list of every PCM-Net profile and of the download tool is what it was."""

from __future__ import annotations

import dataclasses

import pytest

from caption_curation.config import Config, load_config
from caption_curation.pinned_models import pinned_models
from fakes.paths import CONFIGS, PROFILES


def names(config: Config, **options: object) -> list[str]:
    return [row["name"] for row in pinned_models(config, ("pairing",), **options)]


def pcmnet_twin(config: Config) -> Config:
    """The same profile with the PCM-Net captioner."""
    return dataclasses.replace(
        config, training=dataclasses.replace(config.training, captioner="pcmnet")
    )


def test_the_viecap_profile_lists_the_gpt2_snapshot_as_needed() -> None:
    config = load_config(CONFIGS / "coco-viecap.toml")
    rows = {row["name"]: row for row in pinned_models(config, ("training",))}
    assert rows["gpt2"]["model"] == "openai-community/gpt2"
    assert rows["gpt2"]["revision"] == "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    assert rows["gpt2"]["needed"] and rows["gpt2"]["file"] is None
    assert "training" in rows["gpt2"]["needed_by"]
    assert (rows["gpt2"]["model"], rows["gpt2"]["revision"]) == (
        config.viecap.gpt2_repo,
        config.viecap.gpt2_revision,
    )


def test_the_gpt2_row_is_the_only_difference_to_the_pcmnet_list() -> None:
    config = load_config(CONFIGS / "coco-viecap.toml")
    with_gpt2 = pinned_models(config, ("training",))
    without = pinned_models(pcmnet_twin(config), ("training",))
    assert [row["name"] for row in with_gpt2] == [*(row["name"] for row in without), "gpt2"]
    assert with_gpt2[:-1] == without  # the existing rows, their order and their content


@pytest.mark.parametrize(
    "path",
    [p for p in PROFILES if p.name not in ("coco-viecap.toml", "coco-viecap-smoke.toml")],
    ids=lambda p: p.name,
)
def test_no_pcmnet_profile_lists_gpt2(path) -> None:
    config = load_config(path)
    assert "gpt2" not in names(config)
    assert "gpt2" not in names(config, every_model=True)


def test_the_download_tool_list_is_unchanged() -> None:
    """``tools/prepare_resources.py`` lists the snapshots of the default configuration with
    ``every_model``; it names no key of GPT-2 (``DOWNLOADS`` has none), so none may appear."""
    assert names(Config(), every_model=True) == [
        "siglip2",
        "clip",
        "minilm",
        "flux2_klein_4b",
        "flux2_klein_4b_fp8",
        "qjudger_nvfp4",
        "sd14",
    ]
