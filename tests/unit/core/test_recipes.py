"""The recipes of the pairing arms: validation, the stages a recipe implies, the renderer's bank."""

from __future__ import annotations

from dataclasses import replace

import pytest

from caption_curation.config import Config
from caption_curation.pairing.construction import CONSTRUCTIONS, NUM_OTHER_PICTURES
from caption_curation.recipes import SELECTORS, PairingRecipe, SelectionRecipe
from caption_curation.registry import ARM_STAGES, pairing_arm, stages_of

MAIN = PairingRecipe(SelectionRecipe("priority", 0.4))
SOURCE_STAGES = ("prepare", "features_assignment")


# ---- SelectionRecipe ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "selection_recipe",
    [
        SelectionRecipe("priority", 0.40),
        SelectionRecipe("priority", share=0.05),
        SelectionRecipe("priority", share=1.0),
        SelectionRecipe("priority", share=1),
        SelectionRecipe("random", 0.40),
        SelectionRecipe("random", share=0.10),
        SelectionRecipe("none"),
    ],
)
def test_valid_selection_recipes(selection_recipe: SelectionRecipe) -> None:
    assert selection_recipe.selector in SELECTORS


@pytest.mark.parametrize(
    "arguments, message",
    [
        (("oracle",), "Unknown render selector"),
        (("priority",), "states its share"),
        (("random",), "states its share"),
        (("priority", 0.0), "requires renders"),
        (("random", 0.0), "requires renders"),
        (("priority", -0.1), "share must lie"),
        (("priority", 1.5), "share must lie"),
        (("priority", float("nan")), "share must lie"),
        (("priority", True), "states its share"),
        (("priority", "5%"), "states its share"),
        (("none", 0.05), "has no share"),
        (("none", 0.0), "has no share"),
    ],
)
def test_invalid_selection_recipes_are_refused(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SelectionRecipe(*arguments)


def test_only_the_priority_selector_reads_stage_03() -> None:
    assert not SelectionRecipe("none").renders and not SelectionRecipe("none").needs_selection
    priority = SelectionRecipe("priority", 0.4)
    assert priority.renders and priority.needs_selection
    random = SelectionRecipe("random", 0.4)
    assert random.renders and not random.needs_selection  # a seeded draw: no pilot, no ranking


# ---- PairingRecipe and its stages ------------------------------------------------------------


def test_recipes_name_their_construction() -> None:
    assert MAIN.construction == "multi_image"
    for construction in CONSTRUCTIONS:
        assert (
            PairingRecipe(SelectionRecipe("none"), construction=construction).construction
            == construction
        )
    with pytest.raises(ValueError, match="Unknown pair construction"):
        PairingRecipe(SelectionRecipe("none"), construction="oracle")


def test_the_stages_follow_from_the_recipe() -> None:
    assert stages_of(None) == (*SOURCE_STAGES, *ARM_STAGES)  # pcmnet, sync, flow
    assert stages_of(MAIN) == (*SOURCE_STAGES, "selection", "pairing", *ARM_STAGES)
    # a random subset needs no pilot, no labels and no ranking: no stage 03
    assert stages_of(PairingRecipe(SelectionRecipe("random", 0.4))) == (
        *SOURCE_STAGES,
        "pairing",
        *ARM_STAGES,
    )
    # the SD pool alone renders nothing and so selects nothing
    assert stages_of(PairingRecipe(SelectionRecipe("none"))) == (
        *SOURCE_STAGES,
        "pairing",
        *ARM_STAGES,
    )
    assert ARM_STAGES == ("training", "evaluation")  # the audit is a stage of the source


# ---- the renderer and its bank ------------------------------------------------------------------


def test_a_recipe_names_its_renderer_and_the_bank_that_holds_its_renders() -> None:
    config = Config()
    assert MAIN.renderer == "flux4b"
    assert MAIN.bank_directory(config) == "data/raw/synthimgcap_coco_flux4b"
    redraw = PairingRecipe(SelectionRecipe("priority", 0.4), renderer="sd14")
    assert redraw.bank_directory(config) == "data/raw/synthimgcap_coco_sd14redraw"
    assert redraw.selection == MAIN.selection  # the same captions, drawn again
    # an arm without renders has no bank; the bank follows the source
    assert PairingRecipe(SelectionRecipe("none")).bank_directory(config) is None
    other = replace(config, source=replace(config.source, name="cc3m"))
    assert MAIN.bank_directory(other) == "data/raw/synthimgcap_cc3m_flux4b"
    assert redraw.bank_directory(other) == "data/raw/synthimgcap_cc3m_sd14redraw"


def test_an_unknown_renderer_or_a_renderer_without_renders_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown renderer"):
        PairingRecipe(SelectionRecipe("priority", 0.4), renderer="dalle")
    with pytest.raises(ValueError, match="without renders has no sd14 renderer"):
        PairingRecipe(SelectionRecipe("none"), renderer="sd14")


# ---- the pictures of other captions and the repeated pair ---------------------------------------


def test_a_recipe_has_the_methods_number_of_other_pictures_unless_it_asks_for_fewer() -> None:
    assert MAIN.other_pictures == NUM_OTHER_PICTURES == 3
    assert PairingRecipe(SelectionRecipe("priority", 0.4), other_pictures=3) == MAIN
    for count in (1, 2, 3):
        recipe = PairingRecipe(SelectionRecipe("priority", 0.4), other_pictures=count)
        assert recipe.other_pictures == count and recipe.construction == "multi_image"
        assert stages_of(recipe) == stages_of(MAIN)  # the same stages as the method
    spec = pairing_arm("x", SelectionRecipe("priority", 0.4), title="x", other_pictures=2)
    assert spec.pairing.other_pictures == 2 and not spec.repeats_pairs
    assert pairing_arm("y", SelectionRecipe("none"), title="y").pairing.other_pictures == 3


@pytest.mark.parametrize("count", [0, 4, -1, True, 2.0, "2", None])
def test_another_number_of_other_pictures_is_refused(count: object) -> None:
    with pytest.raises(ValueError, match="other_pictures must be an integer from 1 to"):
        PairingRecipe(SelectionRecipe("priority", 0.4), other_pictures=count)


def test_a_construction_without_other_pictures_cannot_ask_for_a_number_of_them() -> None:
    with pytest.raises(ValueError, match="gives no pictures of other captions"):
        PairingRecipe(SelectionRecipe("priority", 0.4), "argmax", other_pictures=2)
    assert PairingRecipe(SelectionRecipe("priority", 0.4), "argmax").other_pictures == 3
    # every construction with the flows of the other pictures may run fewer of them
    for construction in ("multi_image", "multi_image_no_reuse", "one_image"):
        PairingRecipe(SelectionRecipe("none"), construction, other_pictures=1)


def test_only_one_image_repeats_a_pair() -> None:
    selection = SelectionRecipe("priority", 0.4)
    assert {c: PairingRecipe(selection, c).repeats_pairs for c in CONSTRUCTIONS} == {
        "multi_image": False,
        "multi_image_no_reuse": False,
        "argmax": False,
        "one_image": True,
    }
    assert pairing_arm("z", selection, "one_image", title="z").repeats_pairs
