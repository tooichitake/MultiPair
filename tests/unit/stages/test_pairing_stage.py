"""Stage 04 without models: inputs, metric scopes, what later stages read, gate P and the pairing
table."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest

from caption_curation import registry
from caption_curation.config import Config
from caption_curation.context import RunContext, StageNotReadyError
from caption_curation.data.feature_store import FeatureStore
from caption_curation.data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from caption_curation.selection.pilot import gain_labels
from caption_curation.stages import evaluation as evaluation_stage
from caption_curation.stages import (
    fit_inputs,
    layout,
    pairing_build,
    pairing_inputs,
    pairing_metrics,
    pairing_tables,
)
from caption_curation.stages import pairing as pairing_stage
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import load_npz, write_json, write_jsonl
from fakes.stage_inputs import CAPTIONS, context, finish


def arm_with_view(ctx: RunContext, arm: str, renders: int) -> Path:
    """A finished pairing directory whose feature view holds ``renders`` rows (0: empty)."""
    directory = finish(ctx, "pairing", arm)
    Pairs(
        np.zeros(1, np.int32),
        np.zeros(1, np.int64),
        np.zeros(1, np.int16),
        np.ones(1, np.float32),
        np.zeros(1, np.int8),
    ).save(directory / "pairs.npz")
    view = FeatureStore(directory / layout.FEATURES)
    if renders:
        source = directory / "global.npy"
        np.save(source, np.zeros((renders, 4), np.float16))
        view.add("clip_global", source)
    view.save()
    return directory


def pairing_record(**changes) -> dict:
    """A pairing.json of a COCO arm at the scale of the study (numbers of a past build)."""
    summary = {
        "construction": "multi_image",
        "captions": 542_401,
        "keep_count": 488_160,
        "kept_pairs": 488_160,
        "first_flow_left": 12_000,
        "pairs": 679_953,
        "captions_with_pairs": 488_160,
        "own_pairs": 234_124,
        "other_pairs": 445_829,
        "own_pair_share": 0.344,
        "reuse_weight": 0.0454006,
        "reuse_weight_searched": True,
        "effective_images": 364_197.9,
        "max_reuse": 46,
        "render_share": 0.0655,
    }
    summary.update(changes)
    return {"summary": summary, "invariants": {"a": True, "b": True}}


def gate_context(tmp_path: Path, arm: str = "repair") -> RunContext:
    return RunContext(tmp_path, Config(), "pairing", arm)


def with_roles(count: int = 3) -> Pairs:
    return Pairs(
        np.arange(count, dtype=np.int32),
        np.arange(count, dtype=np.int64),
        np.zeros(count, np.int16),
        np.ones(count, np.float32),
        np.zeros(count, np.int8),
        np.full(count, ROLE_OWN, np.int8),
    )


def test_preflight_names_what_the_arm_still_needs(tmp_path: Path) -> None:
    ctx = context(tmp_path, "repair")
    # (``preflight`` adds the identity check to these requirements; it is run on a project in the
    # integration tests)
    with pytest.raises(StageNotReadyError, match="features_assignment"):
        pairing_stage.require_inputs(ctx)
    finish(ctx, "features_assignment")
    with pytest.raises(StageNotReadyError, match="selection"):
        pairing_stage.require_inputs(ctx)
    finish(ctx, "selection")
    pairing_stage.require_inputs(ctx)
    for free in ("repair_random", "repair_no_render"):  # these need no stage 03
        pairing_stage.require_inputs(context(tmp_path, free))
    redraw = context(tmp_path, "repair_sd14")  # the redraw selects with the ranking
    pairing_stage.require_inputs(redraw)
    (redraw.stage_directory("selection") / "receipt.json").unlink()
    with pytest.raises(StageNotReadyError, match="selection"):
        pairing_stage.require_inputs(redraw)


def test_a_command_for_a_baseline_has_no_pairing_stage(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="no pairing recipe"):
        pairing_inputs.recipe_of(context(tmp_path, "sync"))


def test_captions_with_the_same_text_share_a_group() -> None:
    groups = pairing_build.text_groups(["a dog", "a cat", "a dog", "a bird", "a cat"])
    assert groups.tolist() == [0, 1, 0, 2, 1]


def test_the_metrics_are_written_for_the_scopes_the_pairs_have() -> None:
    def pairs(origin, role=None) -> Pairs:
        count = len(origin)
        return Pairs(
            np.arange(count, dtype=np.int32),
            np.arange(count, dtype=np.int64),
            np.zeros(count, np.int16),
            np.ones(count, np.float32),
            np.asarray(origin, np.int8),
            None if role is None else np.asarray(role, np.int8),
        )

    assert set(pairing_metrics.metric_scopes(pairs([0, 0]))) == {"all"}
    assert set(pairing_metrics.metric_scopes(pairs([0, 1, 1]))) == {"all", "render"}
    both = pairing_metrics.metric_scopes(pairs([0, 1], [ROLE_OWN, ROLE_OTHER]))
    assert set(both) == {"all", "render", "own", "other"} and both["other"].tolist() == [
        False,
        True,
    ]
    assert set(pairing_metrics.metric_scopes(pairs([0, 0], [ROLE_OWN, ROLE_OWN]))) == {"all", "own"}


def test_training_and_evaluation_find_the_pairs_and_the_renders_of_an_arm(tmp_path: Path) -> None:
    ctx = context(tmp_path, "repair", "training")
    arm_with_view(ctx, "repair", renders=7)
    arm_with_view(ctx, "repair_no_render", renders=0)
    assert layout.pairs_path(ctx, "repair") == (
        ctx.stage_directory("pairing", "repair") / "pairs.npz"
    )
    assert len(Pairs.load(layout.pairs_path(ctx, "repair_no_render"))) == 1
    images = [
        {"image_id": f"i{i}", "path": f"p{i}", "sha256": f"s{i}", "caption_row": i}
        for i in range(CAPTIONS)
    ]
    write_jsonl(finish(ctx, "prepare") / layout.TABLES / "images.jsonl", images)
    for arm, expected in (("repair", CAPTIONS + 7), ("repair_no_render", CAPTIONS)):
        assert evaluation_stage.image_count(ctx, arm) == expected
    assert len(fit_inputs.generated_features(ctx, "repair")["clip_global"]) == 7
    assert fit_inputs.generated_features(ctx, "sync") is None
    # an arm without renders has an empty view, which the training inputs add nothing from
    assert not fit_inputs.generated_features(ctx, "repair_no_render").index["arrays"]
    assert registry.method_spec("repair_no_render").producer == "pairing"


def test_gate_p_passes_for_the_study_numbers_and_records_every_quantity(tmp_path: Path) -> None:
    ctx = gate_context(tmp_path)
    gates = pairing_metrics.pairing_gates(
        ctx, pairing_record(), with_roles(), np.empty(0, int), "flux4b"
    )
    assert gates["passes"] and gates["bank_missing"] == 0
    assert gates["pairs_per_kept_caption"] == pytest.approx(679_953 / 488_160)
    assert gates["exit_share"] == pytest.approx(12_000 / 542_401)
    assert gates["pairs_as_constructed"] == 234_124 + 445_829 == gates["pairs"]
    assert gates["reuse_weight_searched"] and gates["max_reuse"] == 46


def test_gate_p_fails_on_a_kept_caption_without_a_pair_a_broken_invariant_or_a_missing_render(
    tmp_path: Path,
) -> None:
    ctx = gate_context(tmp_path)
    nothing = np.empty(0, int)

    def passes(**changes) -> bool:
        record = pairing_record(**changes)
        return pairing_metrics.pairing_gates(ctx, record, with_roles(), nothing, "flux4b")["passes"]

    assert passes()
    assert not passes(captions_with_pairs=488_000)  # a kept caption without a pair
    assert not passes(own_pairs=1)  # pairs are not own + other
    broken = pairing_record()
    broken["invariants"]["b"] = False
    gates = pairing_metrics.pairing_gates(ctx, broken, with_roles(), nothing, "flux4b")
    assert not gates["passes"] and gates["invariants_failed"] == 1


def test_gate_p_for_a_construction_without_a_flow_has_no_weight_and_one_picture(
    tmp_path: Path,
) -> None:
    """The argmax control: no reuse weight, every pair is the caption's only picture."""
    ctx = gate_context(tmp_path, arm="repair_argmax")
    record = pairing_record(
        construction="argmax",
        reuse_weight=None,
        reuse_weight_searched=False,
        pairs=488_160,
        own_pairs=None,
        other_pairs=None,
        first_flow_left=0,
    )
    plain = dataclasses.replace(with_roles(), role=None)
    gates = pairing_metrics.pairing_gates(ctx, record, plain, np.empty(0, int), "flux4b")
    assert gates["passes"] and gates["reuse_weight"] is None
    assert gates["pairs_as_constructed"] == 488_160 and gates["exit_share"] == 0.0


def gain_inputs(
    tmp_path: Path, count: int = 7
) -> tuple[RunContext, FeatureStore, np.ndarray, dict]:
    """A pool store of ``count + 3`` captions with SigLIP2 vectors, the arm's bank view of the
    renders of ``rows`` and the vectors the gain is expected from."""
    rng = np.random.default_rng(3)
    pool = {name: rng.normal(size=(count + 3, 5)).astype(np.float32) for name in ("t", "i")}
    rows = np.array([9, 2, 5, 0, 7, 3, 1][:count], dtype=np.int64)
    renders = rng.normal(size=(count, 5)).astype(np.float32)
    ctx = gate_context(tmp_path)
    directory = ctx.output
    (directory / layout.FEATURES).mkdir(parents=True)
    view = FeatureStore(directory / layout.FEATURES)
    np.save(directory / "renders.npy", renders)
    view.add("siglip_image", directory / "renders.npy")
    view.save()
    shared = tmp_path / "pool"
    shared.mkdir()
    store = FeatureStore(shared)
    for name, key in (("t", "siglip_text"), ("i", "siglip_image")):
        np.save(shared / f"{name}.npy", pool[name])
        store.add(key, shared / f"{name}.npy")
    store.save()
    expected = gain_labels(pool["t"][rows], pool["i"][rows], renders)
    return ctx, FeatureStore.open(shared), rows, {"labels": expected}


def test_the_render_gain_is_the_pilot_label_over_the_whole_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, store, rows, expected = gain_inputs(tmp_path)
    labels = expected["labels"]
    summary = pairing_metrics.render_gain(ctx, store, rows)
    columns = load_npz(ctx.output / "metrics" / "render_gain.npz")
    assert np.array_equal(columns["caption_row"], rows) and columns["caption_row"].dtype == np.int64
    for name in ("fit_sd", "fit_render", "gain"):
        assert columns[name].dtype == np.float32
        np.testing.assert_allclose(columns[name], getattr(labels, name), rtol=1e-6)
    gain = columns["gain"].astype(np.float64)
    assert summary == {
        "captions": 7,
        "mean_fit_sd": pytest.approx(columns["fit_sd"].astype(np.float64).mean()),
        "mean_fit_render": pytest.approx(columns["fit_render"].astype(np.float64).mean()),
        "mean_gain": pytest.approx(gain.mean()),
        "median_gain": pytest.approx(np.median(gain)),
        "share_gain_positive": pytest.approx((gain > 0).mean()),
        "groups": None,
    }
    assert all(type(value) in (int, float) for key, value in summary.items() if key != "groups")
    # blocks of rows smaller than the set give the same columns
    small = gate_context(tmp_path / "small")
    shutil.copytree(ctx.output / layout.FEATURES, small.output / layout.FEATURES)
    monkeypatch.setattr(pairing_metrics, "GAIN_BLOCK_ROWS", 3)
    assert pairing_metrics.render_gain(small, store, rows) == summary
    again = load_npz(small.output / "metrics" / "render_gain.npz")
    assert all(np.array_equal(again[name], columns[name]) for name in columns)


def test_the_render_gain_by_group_equals_numpy_on_the_slices(tmp_path: Path) -> None:
    ctx, store, rows, _ = gain_inputs(tmp_path)
    summary = pairing_metrics.render_gain(ctx, store, rows, groups={"pilot": 2, "rest": 5})
    columns = load_npz(ctx.output / "metrics" / "render_gain.npz")
    assert list(summary["groups"]) == ["pilot", "rest"]
    for name, part in (("pilot", slice(0, 2)), ("rest", slice(2, 7))):
        gain = columns["gain"][part].astype(np.float64)
        group = summary["groups"][name]
        assert group["captions"] == len(gain)
        assert group["mean_gain"] == pytest.approx(gain.mean())
        assert group["median_gain"] == pytest.approx(np.median(gain))
        assert group["share_gain_positive"] == pytest.approx((gain > 0).mean())
        assert group["mean_fit_sd"] == pytest.approx(
            columns["fit_sd"][part].astype(np.float64).mean()
        )
        assert group["mean_fit_render"] == pytest.approx(
            columns["fit_render"][part].astype(np.float64).mean()
        )
    assert summary["groups"]["pilot"] != summary["groups"]["rest"]


def test_render_gain_groups_that_do_not_sum_to_the_set_are_refused(tmp_path: Path) -> None:
    ctx, store, rows, _ = gain_inputs(tmp_path)
    with pytest.raises(IntegrityError):
        pairing_metrics.render_gain(ctx, store, rows, groups={"pilot": 2, "rest": 4})


def test_an_arm_without_renders_has_no_render_gain(tmp_path: Path) -> None:
    ctx = gate_context(tmp_path)
    assert pairing_metrics.render_gain(ctx, FeatureStore(tmp_path), np.empty(0, np.int64)) is None
    assert not (ctx.output / "metrics" / "render_gain.npz").exists()


def test_a_finished_render_gain_is_read_and_not_computed_again(tmp_path: Path) -> None:
    ctx, store, rows, _ = gain_inputs(tmp_path)
    first = pairing_metrics.render_gain(ctx, store, rows)
    (ctx.output / layout.FEATURES / "index.json").unlink()  # the bank view is not needed again
    assert pairing_metrics.render_gain(ctx, store, rows) == first


def test_the_render_gain_table_shows_the_summary_and_is_empty_without_renders() -> None:
    gain = {
        "captions": 216_960,
        "mean_fit_sd": 0.1,
        "mean_fit_render": 0.2,
        "mean_gain": 0.1,
        "median_gain": 0.09,
        "share_gain_positive": 0.8,
        "groups": None,
    }
    table = pairing_tables.render_gain_table({"render_gain": gain})
    assert table.shape == (6, 1) and table.iloc[0, 0] == "216,960"
    priority = {**gain, "groups": {"pilot": {**gain, "captions": 5_000}, "long": {**gain}}}
    table = pairing_tables.render_gain_table({"render_gain": priority})
    assert (
        list(table.columns) == ["whole set", "pilot", "long"]
        and table.loc[:, "pilot"].iloc[0] == "5,000"
    )
    assert pairing_tables.render_gain_table({"render_gain": None}).empty


def test_the_gate_table_shows_the_values_of_the_train_stop_at_full_precision(
    tmp_path: Path,
) -> None:
    write_json(
        tmp_path / "identity.json",
        {"render_rows_sha256": "92b3d014" + "0" * 56, "render_rows": 216_960},
    )
    write_json(tmp_path / "front_end.json", {"key": "56e62455b379619b"})
    groups = {"pilot": 5_000, "poor_match": 39_975, "long_captions": 171_985, "order_sha256": "x"}
    summary = {
        "pairing": {"min_score": 0.75390625, "cut_score": 0.78369140625, "reuse_weight": 0.0355293},
        "pool": {"priority": groups},
        "gates": {"pairs": 1_106_943, "invariants_checked": 17, "bank_missing": 0},
    }
    table = pairing_tables.gates_table(tmp_path, summary)
    assert table["render set sha256 (int64 rows)"].startswith("92b3d014")
    assert table["render set rows"] == "216960" and table["group: long_captions"] == "171985"
    assert "group: order_sha256" not in table.index
    assert table["front-end key"] == "56e62455b379619b"
    assert table["cut score"] == "0.78369140625" and table["reuse weight"] == "0.0355293"
    assert table["gate: pairs"] == "1106943" and table["gate: bank_missing"] == "0"


def test_the_pairing_table_shows_a_missing_reuse_weight_as_a_dash() -> None:
    counts = {
        "reuse_weight": None,
        "pairs": 5,
        "pictures_per_caption": {"1": 5},
    }
    table = pairing_tables.pairing_table({"pairing": counts})
    assert table["reuse weight w"] == "-" and table["training pairs"] == "5"
