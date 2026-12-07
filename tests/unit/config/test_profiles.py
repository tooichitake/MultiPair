"""The recipe every repository profile shares: one training arithmetic, three seeds, 16 windows."""

from __future__ import annotations

import pytest

from caption_curation.config import load_config
from caption_curation.context import load_project_config
from caption_curation.registry import method_spec
from caption_curation.utils.io import read_json
from fakes.paths import CONFIGS, PROFILES, REPOSITORY
from fakes.profiles import CONTROL_ARMS

MAIN_RECORD = "protocols/r22-protocol.json"
CONTROLS = "configs/coco-controls.toml"


def test_every_profile_trains_with_bf16() -> None:
    for path in PROFILES:
        assert load_config(path).training.precision == "bf16", path.name


@pytest.mark.parametrize("source", ["coco", "flickr30k", "cc3m", "ss1m"])
def test_the_formal_profiles_train_16_windows_with_the_three_seeds(source: str) -> None:
    training = load_config(CONFIGS / f"{source}.toml").training
    assert training.windows == 16 and training.seeds == (1234, 1235, 1236)


def test_the_coco_audit_rates_the_baselines_and_the_main_arm() -> None:
    """The SD1.4 redraw arm is trained and read, not audited."""
    assert load_config(CONFIGS / "coco.toml").audit.arms == ("sync", "pcmnet", "repair")


def test_the_smoke_profiles_audit_the_small_panels_of_the_coco_smoke() -> None:
    """A smoke audit only shows that the stage works: hours of judge time are for the formal run."""
    panel = ("sample_pairs", "render_pairs", "human_sample_pairs", "human_render_pairs")
    coco = load_config(CONFIGS / "coco-smoke.toml").audit
    flickr = load_config(CONFIGS / "flickr30k-smoke.toml").audit
    assert [getattr(flickr, name) for name in panel] == [getattr(coco, name) for name in panel]
    assert coco.sample_pairs < load_config(CONFIGS / "coco.toml").audit.sample_pairs


def test_the_controls_profile_trains_the_control_arms_in_the_coco_tree_under_its_own_record() -> (
    None
):
    controls = load_project_config(
        CONTROLS, REPOSITORY
    )  # resolved and checked against the registry
    coco = load_project_config("configs/coco.toml", REPOSITORY)
    assert controls.training.methods == CONTROL_ARMS
    assert all(method_spec(arm).producer == "pairing" for arm in controls.training.methods)
    assert controls.experiment.protocol == "protocols/r22-protocol-controls.json"
    assert coco.experiment.protocol == MAIN_RECORD != controls.experiment.protocol
    assert controls.audit.arms == () and not controls.experiment.smoke
    # the run tree, the captioner, the recipe, the seeds and the benchmarks of the COCO profile
    assert controls.run_directory(REPOSITORY) == coco.run_directory(REPOSITORY)
    assert controls.experiment.study_id == coco.experiment.study_id
    assert controls.training.captioner == coco.training.captioner == "pcmnet"
    assert (controls.training.seeds, controls.training.windows) == ((1234, 1235, 1236), 16)
    assert controls.pcmnet == coco.pcmnet and controls.evaluation == coco.evaluation
    # stages 01-04 are those of the COCO run: the receipts of the shared stages carry this hash
    assert controls.shared_identity == coco.shared_identity
    assert controls.identity != coco.identity  # the fits and readings are another profile's
    # the profile differs from its parent in the arms, the audit and the record alone
    differing = {
        (section, key)
        for section in ("experiment", "training", "audit")
        for key in vars(getattr(coco, section))
        if getattr(getattr(coco, section), key) != getattr(getattr(controls, section), key)
    }
    assert differing == {("experiment", "protocol"), ("training", "methods"), ("audit", "arms")}


def test_the_profiles_of_the_main_record_still_resolve_to_what_it_recorded() -> None:
    """The record of the five profiles is not written again when an arm is registered: every
    profile it lists resolves to the configuration identity and the arms the record holds, and no
    control arm or control profile is in it."""
    record = read_json(REPOSITORY / MAIN_RECORD)
    assert list(record["profiles"]) == [
        "configs/coco.toml",
        "configs/coco-viecap.toml",
        "configs/flickr30k.toml",
        "configs/cc3m.toml",
        "configs/ss1m.toml",
    ]
    for profile, entry in record["profiles"].items():
        config = load_project_config(profile, REPOSITORY)
        assert config.identity == entry["config_identity"], profile
        assert list(config.training.methods) == entry["arms"], profile
        assert config.experiment.protocol == MAIN_RECORD, profile
        assert not set(entry["arms"]) & set(CONTROL_ARMS), profile
    assert CONTROLS not in record["profiles"]
