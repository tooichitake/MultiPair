"""The captioners of the registry: each is a module with a ``STAGE`` of its name, a profile chooses
one by ``[training] captioner``, and a PCM-Net profile never loads the ViECap module."""

from __future__ import annotations

import ast
import importlib
import typing
from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation import registry
from caption_curation.config import Config, load_config
from caption_curation.profile_validation import validate
from caption_curation.registry import CAPTIONER_NAMES, CAPTIONERS, captioner_stage
from caption_curation.stages.captioner import CaptionerStage
from fakes.paths import CONFIGS, REPOSITORY


@pytest.mark.parametrize("spec", CAPTIONERS, ids=lambda spec: spec.name)
def test_every_registered_captioner_is_a_module_with_a_stage_of_its_name(spec) -> None:
    stage = importlib.import_module(spec.module).STAGE
    assert isinstance(stage, CaptionerStage) and stage.name == spec.name
    assert spec.title and isinstance(stage.dictionary, dict) and "files" in stage.dictionary
    assert hasattr(Config(), spec.name)  # the section of its recipe


@pytest.mark.parametrize("spec", CAPTIONERS, ids=lambda spec: spec.name)
def test_the_name_of_a_captioner_is_the_same_wherever_it_is_written(spec) -> None:
    """The registry entry, the stage, the kit the stage builds and the trainer the kit builds each
    carry the name; the kit's goes into ``job.json`` and the recipe hash, the trainer's into every
    checkpoint and is checked when a fit resumes, so a rename in one place must fail here."""
    stage_class = type(importlib.import_module(spec.module).STAGE)
    kit_class = typing.get_type_hints(stage_class.fit_kit)["return"]
    trainer_class = typing.get_type_hints(kit_class.build_trainer)["return"]
    assert stage_class.name == kit_class.captioner == trainer_class.captioner == spec.name
    assert spec.name == Config().training.captioner or hasattr(Config(), spec.name)


def test_a_profile_chooses_its_captioner_by_the_training_key() -> None:
    for profile, name in (("coco.toml", "pcmnet"), ("coco-viecap.toml", "viecap")):
        config = load_config(CONFIGS / profile)
        assert captioner_stage(config).name == name == config.training.captioner
    assert CAPTIONER_NAMES == ("pcmnet", "viecap")
    only = [spec.name for spec in CAPTIONERS]
    assert only == sorted(set(only))  # one entry each


def test_an_unknown_captioner_is_refused_when_the_profile_is_checked_and_when_it_is_asked_for(
    tmp_path: Path,
) -> None:
    config = Config()
    config = replace(config, training=replace(config.training, captioner="x"))
    with pytest.raises(ValueError, match="captioner must be one of"):
        validate(config)
    with pytest.raises(ValueError, match="Unknown captioner 'x'"):
        captioner_stage(config)


def test_a_viecap_profile_without_the_retrieval_entry_of_a_benchmark_it_decodes_is_refused() -> (
    None
):
    config = load_config(CONFIGS / "coco-viecap.toml")
    validate(config)
    viecap = config.viecap
    shrunk = replace(viecap, retrieval={k: v for k, v in viecap.retrieval.items() if k != "nocaps"})
    with pytest.raises(ValueError, match="no retrieval entry for the benchmark 'nocaps'"):
        validate(replace(config, viecap=shrunk))


def test_the_stage_modules_import_no_captioner_module_at_module_level() -> None:
    """A PCM-Net profile imports neither the ViECap stage nor transformers: only the registry
    chooses a captioner, when asked."""
    names = {spec.module.rsplit(".", 1)[1] for spec in CAPTIONERS}
    for path in (
        "registry.py",
        "stages/training.py",
        "stages/training_fits.py",
        "stages/evaluation_scoring.py",
    ):
        tree = ast.parse((REPOSITORY / "src/caption_curation" / path).read_text(encoding="utf-8"))
        imported = {
            alias.name.rsplit(".", 1)[-1]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        } | {
            node.module.rsplit(".", 1)[-1]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert not names & imported, path
    assert registry.captioner_stage.__module__ == "caption_curation.registry"
