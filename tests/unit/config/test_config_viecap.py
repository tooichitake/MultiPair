"""The second captioner in the configuration: the ``[viecap]`` section, the ``[training] captioner``
key and the two ViECap profiles. Nothing of an existing profile changes: every one of them still
trains PCM-Net and carries the default ``[viecap]`` section."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation import run
from caption_curation.config import (
    Config,
    PcmnetConfig,
    RetrievalEntry,
    ViecapConfig,
    ViecapModelConfig,
    load_config,
    to_dict,
)
from caption_curation.profile_validation import validate
from caption_curation.registry import CAPTIONER_NAMES
from fakes.paths import CONFIGS, PROFILES

VIECAP_PROFILES = ("coco-viecap.toml", "coco-viecap-smoke.toml")


def load(tmp_path: Path, text: str) -> Config:
    path = tmp_path / "profile.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


# ---- the section and the key -------------------------------------------------------------------


def test_the_captioner_key_and_the_viecap_section_come_last_and_default_to_pcmnet() -> None:
    config = Config()
    assert CAPTIONER_NAMES == ("pcmnet", "viecap")
    assert config.training.captioner == "pcmnet" and config.viecap == ViecapConfig()
    assert config.captioner_recipe is config.pcmnet and isinstance(config.pcmnet, PcmnetConfig)
    resolved = to_dict(config)
    # the recipes come last: the earlier keys of an existing profile keep their order
    assert list(resolved)[-2:] == ["pcmnet", "viecap"]
    assert list(resolved["training"])[-1] == "captioner"


def test_a_captioner_that_is_not_registered_is_refused_when_the_profile_is_checked(
    tmp_path: Path,
) -> None:
    assert load(tmp_path, '[training]\ncaptioner = "viecap"\n').captioner_recipe == ViecapConfig()
    with pytest.raises(ValueError, match=r"captioner must be one of \('pcmnet', 'viecap'\)"):
        validate(load(tmp_path, '[training]\ncaptioner = "clipcap"\n'))


def test_every_registered_captioner_is_a_recipe_section_of_the_configuration() -> None:
    config = Config()
    for name in CAPTIONER_NAMES:
        assert config.training.captioner == "pcmnet"  # the default
        section = getattr(config, name)
        assert section.section == name
        assert section.beam_size >= 1  # the eight keys every recipe has


def test_a_viecap_profile_needs_a_retrieval_entry_for_every_benchmark_it_decodes(
    tmp_path: Path,
) -> None:
    base = '[training]\ncaptioner = "viecap"\n[evaluation]\nbenchmarks = ["coco", "flickr30k"]\n'
    validate(load(tmp_path, base))
    shrunk = replace(load(tmp_path, base), viecap=replace(ViecapConfig(), retrieval={}))
    with pytest.raises(ValueError, match="no retrieval entry for the benchmark 'coco'"):
        validate(shrunk)
    only_coco = {"coco": RetrievalEntry("coco80", 0.4, "beam")}
    shrunk = replace(shrunk, viecap=replace(shrunk.viecap, retrieval=only_coco))
    with pytest.raises(ValueError, match="no retrieval entry for the benchmark 'flickr30k'"):
        validate(shrunk)
    # PCM-Net decodes every benchmark the same way: no table
    validate(load(tmp_path, '[evaluation]\nbenchmarks = ["coco", "flickr30k", "nocaps"]\n'))


def test_the_viecap_section_loads_from_toml_and_rejects_unknown_keys_and_bad_values(
    tmp_path: Path,
) -> None:
    config = load(
        tmp_path,
        '[training]\ncaptioner = "viecap"\n[viecap]\nlearning_rate = 1e-5\nbeam_size = 4\n'
        "retrieval_top_k = 5\n[viecap.model]\nprefix_tokens = 5\n",
    )
    assert config.training.captioner == "viecap"
    assert (config.viecap.learning_rate, config.viecap.beam_size) == (1e-5, 4)
    assert config.viecap.model.prefix_tokens == 5 and config.viecap.model.width == 768
    assert config.viecap.retrieval_top_k == 5
    assert config.viecap.weight_decay == ViecapConfig().weight_decay  # a partial table
    with pytest.raises(KeyError, match=r"\[config.viecap\] has unknown keys \['not_a_key'\]"):
        load(tmp_path, "[viecap]\nnot_a_key = 1\n")
    with pytest.raises(KeyError, match=r"\[config.viecap.model\] has unknown keys"):
        load(tmp_path, "[viecap.model]\nprojector_width = 768\n")
    with pytest.raises(TypeError, match="expected an integer"):
        load(tmp_path, '[viecap.model]\nprefix_tokens = "ten"\n')
    with pytest.raises(ValueError, match="retrieval_top_k must be positive"):
        load(tmp_path, "[viecap]\nretrieval_top_k = 0\n")
    with pytest.raises(ValueError, match="width must be divisible by projector_heads"):
        load(tmp_path, "[viecap.model]\nwidth = 770\nheads = 2\n")


def test_the_retrieval_table_adds_and_replaces_entries_and_refuses_bad_ones(
    tmp_path: Path,
) -> None:
    defaults = ViecapConfig().retrieval
    assert defaults == {
        "coco": RetrievalEntry("coco80", 0.4, "beam"),
        "flickr30k": RetrievalEntry("vgoi", 0.2, "greedy"),
        "nocaps": RetrievalEntry("vgoi", 0.2, "beam"),
    }
    config = load(
        tmp_path,
        "[viecap.retrieval.flickr30k]\nthreshold = 0.3\n"
        '[viecap.retrieval.cc3m]\nvocabulary = "openimages"\nthreshold = 0.1\nsearch = "beam"\n',
    )
    retrieval = config.viecap.retrieval
    assert retrieval["flickr30k"] == RetrievalEntry(
        "vgoi", 0.3, "greedy"
    )  # a partial entry keeps the rest
    assert retrieval["cc3m"] == RetrievalEntry("openimages", 0.1, "beam")
    assert retrieval["coco"] == defaults["coco"] and retrieval["nocaps"] == defaults["nocaps"]
    assert config.viecap.retrieval_entry("cc3m").threshold == 0.1
    with pytest.raises(ValueError, match="no retrieval entry for the benchmark 'cc3m'"):
        ViecapConfig().retrieval_entry("cc3m")
    with pytest.raises(KeyError, match=r"unknown keys \['bias'\]"):
        load(tmp_path, "[viecap.retrieval.coco]\nbias = 1\n")
    with pytest.raises(ValueError, match="vocabulary must be one of"):
        load(tmp_path, '[viecap.retrieval.coco]\nvocabulary = "imagenet"\n')
    with pytest.raises(ValueError, match="search must be one of"):
        load(tmp_path, '[viecap.retrieval.coco]\nsearch = "sampling"\n')
    with pytest.raises(ValueError, match=r"threshold must lie in \[0, 1\]"):
        load(tmp_path, "[viecap.retrieval.coco]\nthreshold = 1.5\n")
    with pytest.raises(TypeError, match="expected a table"):
        load(tmp_path, "[viecap]\nretrieval = 3\n")
    assert ViecapModelConfig().width == 768


def test_the_resolved_configuration_identity_follows_the_viecap_section_of_a_viecap_profile() -> (
    None
):
    base = Config()
    config = replace(base, training=replace(base.training, captioner="viecap"))
    changed = replace(config, viecap=replace(config.viecap, mask_probability=0.3))
    assert config.identity != changed.identity


# ---- the profiles -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path", [p for p in PROFILES if p.name not in VIECAP_PROFILES], ids=lambda p: p.name
)
def test_every_other_profile_still_trains_pcmnet_with_the_default_viecap_section(
    path: Path,
) -> None:
    config = load_config(path)
    assert config.training.captioner == "pcmnet", path.name
    assert config.viecap == ViecapConfig(), path.name


def test_the_viecap_profiles_read_the_banks_and_the_run_tree_of_their_source(
    tmp_path: Path,
) -> None:
    """No bank line and no run name of its own: the formal ViECap profile trains in the tree of
    coco.toml; its smoke profile in the tree of the COCO smoke profile."""
    formal = load_config(CONFIGS / "coco.toml")
    smoke = load_config(CONFIGS / "coco-smoke.toml")
    for name, tree in zip(VIECAP_PROFILES, (formal, smoke), strict=True):
        config = load_config(CONFIGS / name)
        for renderer in ("flux4b", "sd14"):
            assert config.render_bank_path(tmp_path, renderer) == formal.render_bank_path(
                tmp_path, renderer
            )
        assert config.run_directory(tmp_path) == tree.run_directory(tmp_path)


def test_the_viecap_plan_has_no_audit_and_ends_each_arm_with_its_evaluation() -> None:
    config = load_config(CONFIGS / "coco-viecap.toml")
    steps = run.plan(config)
    assert steps[:3] == [("prepare", None), ("features_assignment", None), ("selection", None)]
    assert all(stage != "audit" for stage, _ in steps)
    arms = [(stage, arm) for stage, arm in steps if arm is not None]
    assert arms == [
        ("training", "sync"),
        ("evaluation", "sync"),
        ("training", "pcmnet"),
        ("evaluation", "pcmnet"),
        ("pairing", "repair"),
        ("training", "repair"),
        ("evaluation", "repair"),
    ]


def test_the_viecap_smoke_profile_is_two_windows_of_the_baseline_arm() -> None:
    config = load_config(CONFIGS / "coco-viecap-smoke.toml")
    formal = load_config(CONFIGS / "coco-viecap.toml")
    validate(config)
    assert config.experiment.smoke
    assert config.training.captioner == "viecap"
    assert config.training.methods == ("pcmnet",)  # no pairing stage is needed
    assert config.training.windows == 2 and config.training.seeds == (1234,)
    assert config.viecap.batch_size == formal.viecap.batch_size == 80
    assert config.evaluation.benchmarks == formal.evaluation.benchmarks
    assert config.viecap.beam_size == formal.viecap.beam_size == 5
    assert not config.audit.arms
