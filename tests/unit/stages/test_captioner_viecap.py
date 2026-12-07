"""The ViECap captioner on a tiny run tree: the kit of an arm, stage 05 and its collected fits, with
a tiny model and a toy tokenizer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from caption_curation.stages import layout
from caption_curation.stages import training as training_stage
from caption_curation.stages import viecap_prepare as prepare_module
from caption_curation.stages.captioner_viecap import STAGE, build_model
from caption_curation.stages.dictionaries.training_viecap import VIECAP_TRAINING_DICTIONARY
from caption_curation.stages.viecap_prepare import prepare
from caption_curation.training.loop import train
from caption_curation.utils.io import read_json, read_jsonl
from fakes import viecap_stage
from fakes.dictionaries import check_files, check_sections
from fakes.vectors import features
from fakes.viecap_data import FakeNlp
from fakes.viecap_model import TINY
from fakes.viecap_stage import CAPTIONS, RENDERS

SEED = 1234


def kit_of(ctx, method):
    """What the stage and every concurrent child do: prepare once, then build the kit."""
    return STAGE.fit_kit(ctx, method, STAGE.prepare(ctx))


# ---- the kit of an arm ---------------------------------------------------------------------------


def test_the_kit_of_a_baseline_reads_the_pool_vectors_and_the_sync_budget(
    tiny: viecap_stage.Tiny,
) -> None:
    kit = kit_of(tiny.context("pcmnet"), "pcmnet")
    assert kit.method == "pcmnet" and len(kit.pairs) == CAPTIONS
    # the budget is the SynC arm's: 2 windows of floor(12 / 4) steps, whatever the arm's own pairs
    assert (kit.budget.reference_pairs, kit.budget.steps_per_window) == (CAPTIONS, 3)
    assert kit.budget.total_steps == 6
    own, *extra = kit.benchmarks
    assert own.name == "coco" and len(own.split.image_ids) == 7
    assert [benchmark.name for benchmark in extra] == ["flickr30k"]

    with kit.open_batches(SEED) as source:
        batch = source.assembler.assemble(0, [0, 1, 2, 3], [0, 1, 2, 3])
    assert batch["image_global"].shape == (4, 512)
    assert set(batch) == {
        "image_global",
        "prompt_ids",
        "prompt_mask",
        "caption_ids",
        "caption_mask",
    }
    expected = features(CAPTIONS)[:4].astype(np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(batch["image_global"].numpy(), expected, atol=1e-6)


def test_the_kit_of_a_pairing_arm_reads_the_renders_after_the_pool(tiny: viecap_stage.Tiny) -> None:
    kit = kit_of(tiny.context("repair"), "repair")
    assert len(kit.pairs) == CAPTIONS + RENDERS
    assert kit.budget.total_steps == 6  # the budget does not follow the arm's pair count
    render = CAPTIONS + 1  # the second render
    with kit.open_batches(SEED) as source:
        batch = source.assembler.assemble(0, [1], [render])
    expected = features(RENDERS, seed=21)[:][1].astype(np.float32)
    np.testing.assert_allclose(
        batch["image_global"].numpy()[0], expected / np.linalg.norm(expected), atol=1e-6
    )


def test_a_model_of_the_kit_has_the_tiny_architecture(tiny: viecap_stage.Tiny) -> None:
    model = build_model(tiny.config.viecap, prepare(tiny.context()), "cpu")
    assert model.config == TINY and model.device.type == "cpu"
    assert not list(model.buffers())
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


@pytest.fixture
def openings(tiny: viecap_stage.Tiny, monkeypatch: pytest.MonkeyPatch) -> tuple[list, list]:
    """The tokenizer and tagger openings of the stage, in order of occurrence."""
    tokenizers, taggers = [], []
    monkeypatch.setattr(
        prepare_module,
        "Gpt2Tokenizer",
        lambda snapshot: tokenizers.append(snapshot) or viecap_stage.toy_tokenizer(snapshot),
    )
    monkeypatch.setattr(
        prepare_module,
        "load_tagger",
        lambda path: taggers.append(path) or FakeNlp(viecap_stage.NOUNS),
    )
    return tokenizers, taggers


def test_a_kit_and_its_model_open_the_tokenizer_the_tagger_and_the_banks_once(
    tiny: viecap_stage.Tiny, openings: tuple[list, list]
) -> None:
    kit = kit_of(tiny.context("pcmnet"), "pcmnet")
    kit.build_model("cpu")
    kit.build_trainer(SEED, {})
    assert [len(opened) for opened in openings] == [1, 1] and tiny.opened == [1]


def test_a_stage_run_prepares_once_and_trains_with_that_preparation(
    tiny: viecap_stage.Tiny, openings: tuple[list, list]
) -> None:
    summary = training_stage.run(tiny.context("sync"))
    assert summary["fit_rows"] and summary["preparation"]["banks"]
    assert [len(opened) for opened in openings] == [1, 1] and tiny.opened == [1]


# ---- the stage -----------------------------------------------------------------------------------


def test_the_stage_trains_the_fit_and_writes_what_its_dictionary_says(
    tiny: viecap_stage.Tiny,
) -> None:
    ctx = tiny.context("sync")
    summary = training_stage.run(ctx)
    directory = layout.fit_dir(ctx, "sync", SEED)
    job = read_json(directory / "job.json")
    assert job["status"] == "complete" and job["captioner"] == "viecap"
    assert job["steps"] == 6 and [row["window"] for row in job["windows"]] == [1, 2]
    assert set(job["identity"]) == {"pairs", "budget", "arrays", "recipe"}
    assert summary["captioner"] == "viecap" and summary["pairs"] == CAPTIONS
    assert summary["budget"]["total_steps"] == 6
    assert summary["preparation"]["arrays"]["identity"] == job["identity"]["arrays"]
    assert set(summary["preparation"]["banks"]) == {"coco80", "vgoi"}
    assert (directory / "training_curves.png").is_file()
    assert read_json(ctx.output / "summary.json") == summary
    assert read_json(ctx.output / "data_dictionary.json") == VIECAP_TRAINING_DICTIONARY
    # the weights of the best and of the last window are kept, no resume state, and the step
    # events have the keys of the PCM-Net trainer
    assert job["last"]["step"] == 6 and not (directory / "latest.json").exists()
    assert {path.suffix for path in (directory / "checkpoints").glob("*.pt")} == {".pt"}
    assert all(path.name.startswith("window-") for path in (directory / "checkpoints").glob("*.pt"))
    events = list(read_jsonl(directory / "step_events.jsonl"))
    assert [event["step"] for event in events] == [1, 2, 3, 4, 5, 6]
    assert {"loss", "learning_rate", "gradient_norm", "step_seconds", "loader_wait_seconds"} <= set(
        events[0]
    )

    matches = check_files(ctx.output, VIECAP_TRAINING_DICTIONARY)
    checked = check_sections(
        ctx.output,
        VIECAP_TRAINING_DICTIONARY,
        matches,
        exhaustive=(
            "summary.json",
            "seed_<seed>/job.json",
            "seed_<seed>/step_events.jsonl",
            "seed_<seed>/windows/window_<NN>/<benchmark>/predictions.jsonl",
            "seed_<seed>/windows/window_<NN>/summary.json",
            "events.jsonl",
        ),
    )
    assert checked >= 10


def test_the_stage_collects_the_fit_of_a_child_without_training_again(
    tiny: viecap_stage.Tiny,
) -> None:
    ctx = tiny.context("pcmnet")
    kit = kit_of(ctx, "pcmnet")  # what the concurrent child builds and trains
    directory = layout.fit_dir(ctx, "pcmnet", SEED)
    train(
        kit,
        directory,
        seed=SEED,
        events=ctx.events,
        protocol_sha256=None,
    )
    job_file = directory / "job.json"
    before = (job_file.stat().st_mtime_ns, (directory / "step_events.jsonl").read_bytes())

    summary = training_stage.run(tiny.context("pcmnet"))
    assert (job_file.stat().st_mtime_ns, (directory / "step_events.jsonl").read_bytes()) == before
    assert list(summary["fits"]) == [str(SEED)]
    assert summary["fit_rows"][0]["best_window"] in (1, 2)


def test_an_arm_without_pairs_is_refused_when_its_kit_is_built(tiny: viecap_stage.Tiny) -> None:
    import numpy as np

    from caption_curation.data.pairs import Pairs
    from caption_curation.utils.integrity import IntegrityError

    ctx = tiny.context("pcmnet")
    Pairs(
        np.zeros(0, np.int32),
        np.zeros(0, np.int64),
        np.zeros(0, np.int16),
        np.zeros(0, np.float32),
        np.zeros(0, np.int8),
    ).save(layout.pairs_path(ctx, "pcmnet"))
    with pytest.raises(IntegrityError, match="The arm pcmnet has no pair to train on"):
        kit_of(ctx, "pcmnet")  # before a trainer, a batch or a window exists
    assert not layout.fit_dir(ctx, "pcmnet", SEED).exists()
