"""What a configuration hash covers: every section has a scope, the host keys are left out, and
the two profiles of one source differ only in the part the captioner stages read."""

from __future__ import annotations

import dataclasses

import pytest

from caption_curation.config import CaptionerRecipe, Config, load_config, to_dict
from caption_curation.config.scopes import (
    CAPTIONER,
    HOST_KEYS,
    NEITHER,
    NOT_SHARED_KEYS,
    RECIPE,
    RECIPE_SECTIONS,
    SECTION_SCOPES,
    SHARED,
    SHARED_SECTIONS,
    identity_sections,
    section_view,
)
from caption_curation.registry import CAPTIONER_NAMES
from fakes.paths import CONFIGS
from fakes.profiles import HOST_CHANGES, RESULT_CHANGES, changed

# The scope of every section, stated here and not read from ``SECTION_SCOPES``, so that a wrong
# label fails: a section that can change a product of stages 01-04 is shared, the fits and decodes
# of a captioner are its own, and the audit rates pairs after the fact.
EXPECTED_SCOPES = {
    "experiment": SHARED,  # the device of every model of the run
    "source": SHARED,
    "models": SHARED,
    "sync": SHARED,
    "sd_pool": SHARED,
    "sd_pool_execution": SHARED,
    "render": SHARED,
    "render_execution": SHARED,
    "redraw": SHARED,
    "selection": SHARED,
    "evaluation": SHARED,  # stages 01 and 02 prepare and encode its benchmarks
    "training": CAPTIONER,
    "pcmnet": RECIPE,
    "viecap": RECIPE,
    "audit": NEITHER,
}


def sections() -> set[str]:
    return {field.name for field in dataclasses.fields(Config) if field.name != "path"}


def test_every_section_of_the_configuration_has_a_scope() -> None:
    """A section added to ``Config`` without a scope would be left out of the shared identity."""
    assert set(SECTION_SCOPES) == sections()
    assert set(SECTION_SCOPES.values()) <= {SHARED, CAPTIONER, RECIPE, NEITHER}
    assert set(SHARED_SECTIONS) == {n for n, scope in SECTION_SCOPES.items() if scope == SHARED}


def test_the_scope_of_every_section_is_the_one_stated_in_the_tests() -> None:
    assert SECTION_SCOPES == EXPECTED_SCOPES


def test_the_host_keys_and_the_unshared_keys_are_keys_of_the_configuration() -> None:
    resolved = to_dict(Config())
    for section, key in (*HOST_KEYS, *NOT_SHARED_KEYS):
        assert key in resolved[section], f"[{section}] {key} is not a key"
    for section, _ in NOT_SHARED_KEYS:
        assert SECTION_SCOPES[section] == SHARED  # the exception is to a shared section


def test_every_host_key_has_another_value_in_the_tests() -> None:
    assert set(HOST_CHANGES) == set(HOST_KEYS)
    resolved = to_dict(Config())
    for (section, key), other in HOST_CHANGES.items():
        assert other != resolved[section][key], f"[{section}] {key}: the other value is the default"


@pytest.mark.parametrize(("section", "key"), HOST_KEYS, ids=lambda item: str(item).strip("()'"))
def test_a_host_key_changes_no_identity(section: str, key: str) -> None:
    """Where something lives and how fast it runs is not what a run computes: the machine file, a
    moved cache and a thread count change no identity (``config.json`` still records them)."""
    config = Config()
    other = changed(config, section, **{key: HOST_CHANGES[(section, key)]})
    assert to_dict(other) != to_dict(config)
    assert other.identity == config.identity
    assert other.shared_identity == config.shared_identity


def test_a_key_that_names_a_location_or_a_throughput_is_a_host_key() -> None:
    """A key added later whose name says where something lives or how fast it runs must be named
    in ``HOST_KEYS`` (or, if it changes a result, renamed): the review of the names is one list."""
    words = ("directory", "threads", "workers", "overlap", "chunk", "bytes", "mount", "cgroup")
    resolved = to_dict(Config())
    named = {
        (section, key)
        for section, values in resolved.items()
        for key in values
        if any(word in key for word in words)
    }
    assert named <= set(HOST_KEYS), f"not host keys: {sorted(named - set(HOST_KEYS))}"


@pytest.mark.parametrize("section", sorted(EXPECTED_SCOPES))
def test_a_result_changing_key_of_every_section_moves_the_identities_its_scope_says(
    section: str,
) -> None:
    """One setting of each section: every section moves the identity of the receipts of stages
    05-07, and only a shared section also moves the identity of stages 01-04."""
    config = training(section if section in RECIPE_SECTIONS else "pcmnet")
    other = changed(config, section, **RESULT_CHANGES[section])
    assert other.identity != config.identity
    assert (other.shared_identity != config.shared_identity) is (EXPECTED_SCOPES[section] == SHARED)


def training(captioner: str) -> Config:
    config = Config()
    return dataclasses.replace(
        config, training=dataclasses.replace(config.training, captioner=captioner)
    )


@pytest.mark.parametrize(("trained", "other"), [("pcmnet", "viecap"), ("viecap", "pcmnet")])
def test_the_recipe_of_the_other_captioner_moves_no_identity(trained: str, other: str) -> None:
    """A profile reads the recipe of its own captioner only: an edit of the other recipe moves
    neither identity, an edit of its own moves ``identity`` (and not ``shared_identity``)."""
    config = training(trained)
    elsewhere = changed(config, other, **RESULT_CHANGES[other])
    assert to_dict(elsewhere) != to_dict(config)
    assert elsewhere.identity == config.identity
    assert elsewhere.shared_identity == config.shared_identity
    own = changed(config, trained, **RESULT_CHANGES[trained])
    assert own.identity != config.identity
    assert own.shared_identity == config.shared_identity


def test_the_identity_sections_are_every_section_but_the_untrained_recipes() -> None:
    resolved = to_dict(training("viecap"))
    assert set(identity_sections(resolved)) == set(resolved) - {"pcmnet"}
    # the recipe sections are the sections that hold a captioner's recipe, and they are the
    # registered captioners
    held = tuple(
        field.name
        for field in dataclasses.fields(Config)
        if isinstance(getattr(Config(), field.name, None), CaptionerRecipe)
    )
    assert RECIPE_SECTIONS == held == CAPTIONER_NAMES


@pytest.mark.parametrize(
    ("section", "change", "shared"),
    [
        ("evaluation", {"benchmarks": ("coco", "nocaps")}, True),
        ("experiment", {"smoke": True}, False),  # a smoke profile runs the formal stages 01-04
        ("experiment", {"run": "elsewhere"}, False),  # names, not products: the tree, the study,
        ("experiment", {"study_id": "other-study"}, False),  # the record and the descriptive seed
        ("experiment", {"protocol": "protocols/other.json"}, False),
        ("experiment", {"seed": 7}, False),
        ("training", {"captioner": "viecap"}, False),
    ],
)
def test_a_single_key_moves_the_shared_identity_only_when_it_can_change_stages_one_to_four(
    section: str, change: dict, shared: bool
) -> None:
    config = Config()
    other = changed(config, section, **change)
    assert other.identity != config.identity
    assert (other.shared_identity != config.shared_identity) is shared


def test_two_profiles_that_differ_only_in_the_captioner_share_their_stages_one_to_four() -> None:
    pcmnet = load_config(CONFIGS / "coco.toml")
    viecap = load_config(CONFIGS / "coco-viecap.toml")
    assert pcmnet.training.captioner != viecap.training.captioner
    assert pcmnet.shared_identity == viecap.shared_identity
    assert pcmnet.identity != viecap.identity


def test_a_section_view_names_its_sections_and_drops_the_host_keys() -> None:
    resolved = to_dict(Config())
    view = section_view(resolved, ["models", "training"], left_out=[("training", "windows")])
    assert list(view) == ["models", "training"]
    assert "num_workers" not in view["models"] and "siglip_id" in view["models"]
    assert "concurrent_fits" not in view["training"] and "windows" not in view["training"]
    assert view["training"]["seeds"] == resolved["training"]["seeds"]
