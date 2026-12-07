"""The identity bindings of stages 03 and 04: the selection identity, the arm identity and the
shared front end key."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from caption_curation.assignment.knee import flow_settings
from caption_curation.config import FLUX_4B, Config
from caption_curation.context import RunContext
from caption_curation.recipes import SelectionRecipe
from caption_curation.stages import layout, pairing_front_end, pairing_inputs
from caption_curation.stages import pairing as pairing_stage
from caption_curation.stages import selection as selection_stage
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import hash_json, write_json
from fakes.stage_inputs import (
    CAPTIONS,
    MIN_SCORE,
    PRIORITY_KNOBS,
    captions_table,
    config,
    context,
    finish,
    inputs,
    rows_of,
)


def test_an_identity_is_written_once_and_a_restart_must_bring_the_same(tmp_path: Path) -> None:
    directory = tmp_path / "stage"
    directory.mkdir()
    (directory / "receipt.json").write_text("{}")  # the run context's own files do not count
    (directory / "logs").mkdir()
    layout.bind_identity(directory, {"share": 0.05}, repair="x")
    layout.bind_identity(directory, {"share": 0.05}, repair="x")
    with pytest.raises(IntegrityError, match="other inputs or settings") as error:
        layout.bind_identity(directory, {"share": 0.1}, repair="delete it")
    assert "delete it" in str(error.value) and "share" in str(error.value)


def test_a_directory_with_products_but_no_identity_is_refused(tmp_path: Path) -> None:
    (tmp_path / "pairs.npz").write_bytes(b"")
    with pytest.raises(IntegrityError, match=r"pairs\.npz"):
        layout.bind_identity(tmp_path, {"a": 1}, repair="delete it")


def test_the_selection_identity_follows_the_pilot(tmp_path: Path) -> None:
    table = captions_table()
    ctx = context(tmp_path, None, "selection")
    base = selection_stage.stage_identity(ctx, table, "pool", MIN_SCORE)
    for change in ({"pilot_size": 12}, {"pilot_seed": 8}, {"num_clusters": 4}):
        ctx = RunContext(
            tmp_path,
            dataclasses.replace(
                Config(), selection=dataclasses.replace(config().selection, **change)
            ),
            "selection",
        )
        assert selection_stage.stage_identity(ctx, table, "pool", MIN_SCORE) != base, change
    assert selection_stage.stage_identity(ctx, table, "other", MIN_SCORE) != base


def test_the_selection_identity_ignores_what_only_the_random_arm_uses(tmp_path: Path) -> None:
    """The seed of the random selector is in the identity of ``repair_random``' own pairing
    stage; changing it must not refuse (or invalidate) the stage that every pilot arm shares."""
    table = captions_table()
    base = selection_stage.stage_identity(
        context(tmp_path, None, "selection"), table, "pool", MIN_SCORE
    )
    for change in (
        {"random_seed": 99},
        {"poor_match_share": 0.05},
        {"poor_match_pool_share": 0.2},
        {"min_r2": 0.9},
        {"chunk_rows": 7},
    ):
        other = selection_stage.stage_identity(
            context(tmp_path, None, "selection", **change), table, "pool", MIN_SCORE
        )
        assert other == base, change


def test_the_selection_identity_holds_the_sources_min_score_as_the_retention_bar(
    tmp_path: Path,
) -> None:
    """The source's min_score is the retention bar of the feature columns: a new stage-02 result
    (another minimum score) or a changed flow setting of stage 02 is another identity, not a
    silently reused ranking."""
    table = captions_table()
    ctx = context(tmp_path, None, "selection")
    found = selection_stage.stage_identity(ctx, table, "pool", MIN_SCORE)
    assert found["stage_02"]["min_score"] == MIN_SCORE and "theta" not in found["selection"]
    assert selection_stage.stage_identity(ctx, table, "pool", 0.7) != found
    # the flows of stage 02 are part of what the ranking was made from: the identity names them
    assert found["stage_02"]["assignment"] == flow_settings()


def test_the_arm_identity_follows_the_recipe_and_the_render_set(
    tmp_path: Path,
) -> None:
    rows = np.arange(10, dtype=np.int64)
    selection = finish(context(tmp_path, "repair"), "selection")  # the priority arms read it
    write_json(selection / "identity.json", {"schema": "selection-v1"})

    def identity(arm: str, rows=rows, **changes) -> dict:
        ctx = context(tmp_path, arm, **changes)
        return pairing_stage.arm_identity(ctx, pairing_inputs.recipe_of(ctx), inputs(), rows)

    base = identity("repair_random")
    assert identity("repair_random") == base
    assert identity("repair_random", random_seed=5) != base  # another draw
    assert identity("repair_random", rows=rows[::-1].copy()) != base
    # the same render rows under another construction are another arm
    assert identity("repair_argmax") != identity("repair")
    assert identity("repair_argmax")["construction"] == "argmax"
    assert identity("repair_no_reuse")["construction"] == "multi_image_no_reuse"
    assert identity("repair_no_reuse") != identity("repair")  # the weight rule
    # the minimum score and the kept count are SynC's, handed over by the inputs
    assert base["min_score"] == pytest.approx(0.8) and base["keep_count"] == 180


# SHA-256 of the canonical JSON form of ``arm_identity`` on the inputs of this file (ten render
# rows, the stage-03 identity ``{"schema": "selection-v1"}``) for the pairing arms of the main
# protocol record, taken from the code that made their stored stage 04: a recipe field at its
# default must leave them as they are, or a finished arm would be refused on its next start.
RECORDED_ARM_IDENTITIES = {
    "repair": "5683ffef07783d96f9afdc491f61cc57363c0f89f7a5090ad152d5fd4431d886",
    "repair_no_render": "1efb2a48785571022be26ca318c7335b6431ed11470549ae74a78b16311ba4f9",
    "repair_argmax": "64b2f9ddcf73d62316e17d8c5ff9454cafb4bff33f543fc18852f35df3c23bf0",
    "repair_no_reuse": "3b374459c12286391b309d8c287b5591bd80c0539f2bda2342338cdf8a084d68",
    "repair_random": "bd3fe70c7d1e5e8c978921009bab553a573578872056140ab26ab136a41d017a",
    "repair_all": "fc9d369ed50e48ed5b16ea2dab88bc0f278caf0ca3e5e17f6b8ae6d3f8f96fee",
    "repair_sd14": "b08e53cff5efdc06c06d1a448127687050fff721829914cee3700455155d1c2c",
}
IDENTITY_KEYS = (
    "schema",
    "arm",
    "selector",
    "share",
    "pilot_size",
    "selection",
    "render_rows_sha256",
    "render_rows",
    "construction",
    "other_pictures_per_caption",
    "passes_without_an_own_pair",
    "min_score",
    "keep_count",
    "renderer",
    "render",
    "forward_k",
    "reverse_k",
    "score_dtype",
    "boundary_tolerance",
    "siglip_revision",
    "sbert_revision",
    "rank_tie_break",
    "flow_cost_scale",
    "weight_interval",
    "captions_sha256",
    "pool_images_sha256",
)


def arm_identities(root: Path, arms: tuple[str, ...]) -> dict[str, dict]:
    selection = finish(context(root, "repair"), "selection")
    write_json(selection / "identity.json", {"schema": "selection-v1"})
    rows = np.arange(10, dtype=np.int64)
    found = {}
    for arm in arms:
        ctx = context(root, arm)
        found[arm] = pairing_stage.arm_identity(ctx, pairing_inputs.recipe_of(ctx), inputs(), rows)
    return found


def test_the_identities_of_the_arms_of_the_main_record_are_the_recorded_ones(
    tmp_path: Path,
) -> None:
    identities = arm_identities(tmp_path, tuple(RECORDED_ARM_IDENTITIES))
    assert {arm: hash_json(identity) for arm, identity in identities.items()} == (
        RECORDED_ARM_IDENTITIES
    )
    for identity in identities.values():  # the keys in the order the stored file has them
        assert tuple(identity) == IDENTITY_KEYS
        assert identity["other_pictures_per_caption"] == 3


def test_a_control_arm_differs_from_the_main_arm_in_its_one_component(tmp_path: Path) -> None:
    arms = ("repair", "repair_related1", "repair_related2", "repair_one_image")
    main, one, two, collapsed = arm_identities(tmp_path, arms).values()

    def differing(identity: dict) -> dict:
        return {key: identity[key] for key in identity if identity[key] != main[key]}

    assert differing(one) == {"arm": "repair_related1", "other_pictures_per_caption": 1}
    assert differing(two) == {"arm": "repair_related2", "other_pictures_per_caption": 2}
    assert differing(collapsed) == {"arm": "repair_one_image", "construction": "one_image"}
    # the main arm's render set and renderer: the front end of the main arm is theirs
    rows = np.arange(10, dtype=np.int64)
    keys = {
        arm: pairing_front_end.front_end_key(context(tmp_path, arm), inputs(), rows, FLUX_4B)
        for arm in arms
    }
    assert len(set(keys.values())) == 1


def test_the_front_end_is_shared_by_arms_with_one_render_set_and_only_by_them(
    tmp_path: Path,
) -> None:
    rows = np.arange(10, dtype=np.int64)
    keys = {
        arm: pairing_front_end.front_end_key(context(tmp_path, arm), inputs(), rows, FLUX_4B)
        for arm in ("repair", "repair_argmax", "repair_no_reuse")
    }
    assert len(set(keys.values())) == 1
    ctx = context(tmp_path, "repair")
    assert pairing_front_end.front_end_key(ctx, inputs(), rows[:9], FLUX_4B) != keys["repair"]
    other_pool = pairing_front_end.front_end_key(ctx, inputs("other pool"), rows, FLUX_4B)
    assert other_pool != keys["repair"]
    # the same captions drawn by SD1.4 are other pictures: their own front end
    redraw = pairing_front_end.front_end_key(ctx, inputs(), rows, "sd14")
    assert redraw != keys["repair"]
    assert redraw == pairing_front_end.front_end_key(
        context(tmp_path, "repair_sd14"), inputs(), rows, "sd14"
    )


def test_the_redraw_shares_the_render_rows_of_the_main_arm_and_differs_in_the_renderer_alone(
    priority: RunContext,
) -> None:
    write_json(layout.selection_dir(priority) / "identity.json", {"schema": "selection-v1"})
    rows = {}
    identities = {}
    for arm in ("repair", "repair_sd14"):
        ctx = context(priority.root, arm, **PRIORITY_KNOBS)
        recipe = pairing_inputs.recipe_of(ctx)
        rows[arm] = rows_of(ctx, recipe.selection)
        identities[arm] = pairing_stage.arm_identity(ctx, recipe, inputs(), rows[arm])
    flux, sd14 = rows.values()
    assert flux.tolist() == sd14.tolist()
    first, second = identities.values()
    differing = {key for key in first if first[key] != second[key]}
    assert differing == {"arm", "renderer", "render"}


def test_the_priority_arm_has_its_own_front_end_and_its_identity_holds_its_settings(
    priority: RunContext,
) -> None:
    write_json(layout.selection_dir(priority) / "identity.json", {"schema": "selection-v1"})
    arms = ("repair", "repair_random")

    def identities(**selection) -> tuple[dict, dict]:
        found, keys = {}, {}
        for arm in arms:
            ctx = context(priority.root, arm, **selection)
            recipe = pairing_inputs.recipe_of(ctx)
            rows = rows_of(ctx, recipe.selection)
            found[arm] = pairing_stage.arm_identity(ctx, recipe, inputs(), rows)
            keys[arm] = pairing_front_end.front_end_key(ctx, inputs(), rows, recipe.renderer)
        return found, keys

    base, keys = identities(**PRIORITY_KNOBS)
    assert len(set(keys.values())) == 2  # a render set of its own: a front end of its own
    own = base["repair"]
    assert own["selector"] == "priority" and own["construction"] == "multi_image"
    assert own["share"] == 0.4 and own["selection"]["stage_03"]  # it ranked from stage 03
    assert {name: own["selection"][name] for name in PRIORITY_KNOBS} == PRIORITY_KNOBS
    # the method's other pictures are part of what the arm was made from
    assert own["other_pictures_per_caption"] == 3 and own["passes_without_an_own_pair"] == 1
    frozen = base["repair_random"]
    # no other arm's identity names the settings, and none moves with them
    assert not set(PRIORITY_KNOBS) & set(frozen["selection"])
    moved, moved_keys = identities(poor_match_share=0.0, poor_match_pool_share=0.5)
    assert moved["repair"] != own
    assert moved_keys["repair"] != keys["repair"]
    assert moved["repair_random"] == frozen and moved_keys["repair_random"] == keys["repair_random"]


def test_the_settings_of_the_priority_selection_change_no_other_selection(
    priority: RunContext,
) -> None:
    """The knobs are read by the selector ``priority`` alone: the render set of every other
    selector is the one of the functions it was built from, whatever their values."""
    from caption_curation.selection.score import random_ranking

    seed = priority.config.selection.random_seed
    expected = {
        SelectionRecipe("random", 0.1): random_ranking(CAPTIONS, seed)[:20],
        SelectionRecipe("random", 0.4): random_ranking(CAPTIONS, seed)[:80],
        SelectionRecipe("none"): np.empty(0, dtype=np.int64),
    }
    settings = (
        {},  # the defaults
        PRIORITY_KNOBS,
        {"poor_match_share": 0.0, "poor_match_pool_share": 0.0},
        {"poor_match_share": 1.0, "poor_match_pool_share": 1.0},
    )
    for knobs in settings:
        ctx = context(priority.root, "repair_random", **knobs)
        for recipe, rows in expected.items():
            found = rows_of(ctx, recipe)
            assert found.dtype == np.int64 and found.tolist() == rows.tolist(), (knobs, recipe)


def test_the_arm_identity_holds_the_renderer(tmp_path: Path) -> None:
    rows = np.arange(10, dtype=np.int64)

    def identity(arm: str) -> dict:
        base = Config()
        ctx = RunContext(
            tmp_path,
            dataclasses.replace(base, selection=dataclasses.replace(base.selection, pilot_size=10)),
            "pairing",
            arm,
        )
        recipe = pairing_inputs.recipe_of(ctx)
        return pairing_stage.arm_identity(ctx, recipe, inputs(), rows)

    ranked_dir = finish(context(tmp_path, "repair_sd14"), "selection")  # the redraw reads stage 03
    write_json(ranked_dir / "identity.json", {"schema": "selection-v1"})
    redraw = identity("repair_sd14")
    main = identity("repair_random")
    assert (main["renderer"], redraw["renderer"]) == ("flux4b", "sd14")
    assert main["render"]["renderer"] == "flux4b" and redraw["render"]["renderer"] == "sd14"
    # SD1.4 settings and its own seed stream, not the FLUX recipe
    assert redraw["render"]["settings"]["model_id"] == Config().sd_pool.model_id
    assert redraw["render"]["settings"]["base_seed"] == Config().redraw.base_seed
    assert redraw["render"]["settings"]["attempt_policy"] == "initial"
    assert main["render"]["settings"]["model_id"] == Config().render.model_id
