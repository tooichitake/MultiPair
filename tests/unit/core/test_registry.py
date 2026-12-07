"""The registry and the profile checks against it."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation import registry, run
from caption_curation.config import load_config
from caption_curation.profile_validation import validate
from caption_curation.recipes import SelectionRecipe
from caption_curation.registry import METHOD_NAMES, METHODS, STAGES, stage_spec
from fakes.paths import PROFILES
from fakes.profiles import BASELINES, CONTROL_ARMS, RENDER_ARMS

# --------------------------------------------------------------------------------------------------
# Registry and profiles
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.name)
def test_every_profile_loads_and_names_registered_methods(path: Path) -> None:
    validate(load_config(path))


def test_the_registered_arms_are_the_baselines_and_the_render_arms() -> None:
    assert (*BASELINES, *RENDER_ARMS) == METHOD_NAMES
    assert {spec.name: spec.producer for spec in METHODS} == {
        **dict.fromkeys(BASELINES, "features_assignment"),
        **dict.fromkeys(RENDER_ARMS, "pairing"),
    }
    assert all(registry.method_spec(name).pairing is None for name in BASELINES)
    # the profile arm lists are the trained arms: every one is registered, "flow" is never trained
    for path in PROFILES:
        assert "flow" not in load_config(path).training.methods, path.name
    parsed = run.build_parser().parse_args(["--config", "x", "--method", "repair"])
    assert parsed.method == ["repair"]
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["--config", "x", "--method", "no_such_arm"])


def test_the_arms_are_the_main_recipe_with_exactly_one_component_changed() -> None:
    """The recipes of the arms as a table: selector, share, construction and renderer."""
    recipes = {spec.name: spec.pairing for spec in METHODS if spec.pairing is not None}
    table = {
        name: (r.selection.selector, r.selection.share, r.construction, r.renderer)
        for name, r in recipes.items()
    }
    assert table == {
        "repair": ("priority", 0.40, "multi_image", "flux4b"),
        "repair_no_render": ("none", None, "multi_image", "flux4b"),
        "repair_argmax": ("priority", 0.40, "argmax", "flux4b"),
        "repair_no_reuse": ("priority", 0.40, "multi_image_no_reuse", "flux4b"),
        "repair_random": ("random", 0.40, "multi_image", "flux4b"),
        "repair_all": ("priority", 1.00, "multi_image", "flux4b"),
        "repair_sd14": ("priority", 0.40, "multi_image", "sd14"),
        "repair_related1": ("priority", 0.40, "multi_image", "flux4b"),
        "repair_related2": ("priority", 0.40, "multi_image", "flux4b"),
        "repair_one_image": ("priority", 0.40, "one_image", "flux4b"),
    }
    # the number of pictures of other captions is the method's but for the two arms that lower it
    assert {name: r.other_pictures for name, r in recipes.items() if r.other_pictures != 3} == {
        "repair_related1": 1,
        "repair_related2": 2,
    }
    # each arm differs from the main arm in one component
    main = recipes["repair"]
    for name in ("repair_argmax", "repair_no_reuse"):  # the construction alone
        assert recipes[name].selection == main.selection and recipes[name].renderer == main.renderer
    assert recipes["repair_random"].selection.share == main.selection.share  # the selector
    full = recipes["repair_all"]  # the share alone
    assert full.selection.selector == main.selection.selector
    assert full.construction == main.construction and full.renderer == main.renderer
    redraw = recipes["repair_sd14"]  # the renderer alone
    assert redraw.selection == main.selection and redraw.construction == main.construction
    assert (main.renderer, redraw.renderer) == ("flux4b", "sd14")
    for name in CONTROL_ARMS:  # the main arm's pool and renders, one component changed
        control = recipes[name]
        assert control.selection == main.selection and control.renderer == main.renderer
        assert (control.construction != main.construction) != (
            control.other_pictures != main.other_pictures
        )
    assert [name for name in METHOD_NAMES if registry.method_spec(name).repeats_pairs] == [
        "repair_one_image"
    ]
    # a further arm is one line (the recipe classes validate what an arm may be)
    spec = registry.pairing_arm("repair_s02", SelectionRecipe("priority", share=0.02), title="x")
    assert spec.producer == "pairing"


def test_every_registered_arm_has_its_style() -> None:
    from caption_curation.viz.style import METHOD_STYLES

    assert [style.name for style in METHOD_STYLES] == list(METHOD_NAMES)


TITLES = {
    "pcmnet": "PCM-Net",
    "sync": "SynC",
    "flow": "Reuse-penalized flow",
    "repair": "MultiPair",
    "repair_no_render": "Multi-image pairing, original images",
    "repair_argmax": "SynC + re-rendered images",
    "repair_no_reuse": "MultiPair w/o reuse penalty",
    "repair_random": "Random selection",
    "repair_all": "All captions re-rendered",
    "repair_sd14": "SD v1.4 instead of FLUX",
    "repair_related1": "MultiPair, one related image",
    "repair_related2": "MultiPair, two related images",
    "repair_one_image": "MultiPair, one image per caption",
}


def test_every_arm_has_a_distinct_display_title_that_figures_and_tables_use() -> None:
    """Ids are labels; reports use titles."""
    from caption_curation.viz.style import method_label

    assert {spec.name: spec.title for spec in METHODS} == TITLES
    assert len(set(TITLES.values())) == len(TITLES)
    assert all(registry.method_title(name) == title for name, title in TITLES.items())
    assert all(method_label(name) == title for name, title in TITLES.items())
    # an arm without a title and an unknown name fall back to the id with spaces
    assert registry.method_title("not_an_arm") == "not an arm"
    assert registry.MethodSpec("x_y").title == "" and registry.method_title("x_y") == "x y"


def test_the_registry_is_consistent() -> None:
    assert [spec.number for spec in STAGES] == list(range(1, len(STAGES) + 1))
    assert [spec.name for spec in STAGES if spec.scope == "source"] == [
        "prepare",
        "features_assignment",
        "selection",
        "audit",
    ]
    assert [spec.name for spec in STAGES if spec.scope == "arm"] == [
        "pairing",
        "training",
        "evaluation",
    ]
    assert [spec.name for spec in STAGES if spec.per_captioner] == ["training", "evaluation"]
    assert [spec.name for spec in STAGES if spec.shared] == [
        "prepare",
        "features_assignment",
        "selection",
        "pairing",
    ]
    assert [stage_spec(name).notebook for name in ("selection", "pairing")] == [
        "03_selection",
        "04_pairing",
    ]
    for spec in METHODS:
        stages = [stage_spec(name).number for name in spec.stages]
        assert stages == sorted(stages)


def test_the_budget_reference_is_a_baseline_whose_pairs_stage_two_makes() -> None:
    """Every arm trains as many steps as the reference's retained pairs give; a baseline has its
    pairs from stage 02, so the budget never waits for another arm's pairing."""
    assert registry.BUDGET_REFERENCE in METHOD_NAMES
    assert registry.method_spec(registry.BUDGET_REFERENCE).pairing is None


def test_the_main_arm_is_the_arm_whose_recipe_the_analyses_refer_to() -> None:
    assert registry.MAIN_METHOD in METHOD_NAMES
    assert registry.main_selection() == registry.method_spec(registry.MAIN_METHOD).pairing.selection
    assert registry.main_selection() == SelectionRecipe("priority", 0.40)
    # the random-selection arm renders as many captions as the main arm (the analysis of the
    # selection measures its set at the main arm's budget), and is registered under its own id
    assert registry.RANDOM_METHOD in METHOD_NAMES and registry.RANDOM_METHOD != registry.MAIN_METHOD
    assert (
        registry.random_selection()
        == registry.method_spec(registry.RANDOM_METHOD).pairing.selection
    )
    assert registry.random_selection() == SelectionRecipe("random", 0.40)
    assert registry.random_selection().share == registry.main_selection().share
    with pytest.raises(ValueError, match="has no pairing recipe"):
        registry._selection_of("sync")
    # every arm that is not the main arm differs from it in one component, so the main arm's
    # selection is the one the 40 % arms share
    shares = {
        spec.pairing.selection.share
        for spec in METHODS
        if spec.pairing is not None and spec.pairing.selection.selector == "priority"
    }
    assert shares == {0.40, 1.00}
