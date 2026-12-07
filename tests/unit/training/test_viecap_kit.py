"""The ViECap kit: the identity of a fit (what changes the recipe hash and what does not) and the
batches of its source."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from caption_curation.benchmarks import BenchmarkSpec, benchmark_spec
from caption_curation.config.viecap import RetrievalEntry
from fakes.fit import Spy, toy_pairs
from fakes.viecap_fit import toy_config, toy_kit


def test_the_recipe_follows_the_settings_that_decide_the_weights_and_the_seed_only() -> None:
    config = toy_config()
    kit = toy_kit(config)
    base = kit.identity(1234)
    assert tuple(base) == ("pairs", "budget", "arrays", "recipe")
    assert kit.identity(1234) == base

    def recipe(**sections: object) -> str:
        return replace(kit, **sections).identity(1234)["recipe"]

    viecap, training = config.viecap, config.training
    for name, changed in {
        "learning rate": replace(viecap, learning_rate=2e-5),
        "mask": replace(viecap, mask_probability=0.3),
        "projector layers": replace(viecap, model=replace(viecap.model, projector_layers=2)),
        "warm-up": replace(viecap, warmup_steps=7),
        "second beta": replace(viecap, adam_beta2=0.99),
        "batch": replace(viecap, batch_size=2),
    }.items():
        assert recipe(viecap=changed) != base["recipe"], name
    assert recipe(training=replace(training, precision="bf16")) != base["recipe"]
    assert kit.identity(1235)["recipe"] != base["recipe"]
    for name, changed in {  # only the decoding of a window
        "threshold": replace(viecap, retrieval={"coco": RetrievalEntry("coco80", 0.5, "beam")}),
        "retrieval top-k": replace(viecap, retrieval_top_k=5),
        "beam": replace(viecap, beam_size=7),
    }.items():
        assert recipe(viecap=changed) == base["recipe"], name


def test_the_pairs_the_budget_and_the_arrays_are_identified_on_their_own() -> None:
    config = toy_config()
    base = toy_kit(config).identity(1234)
    more = toy_kit(config, pairs=24).identity(1234)
    assert more["pairs"] != base["pairs"] and more["budget"] == base["budget"]
    longer = toy_kit(config, steps=5).identity(1234)
    assert longer["budget"] != base["budget"] and longer["pairs"] == base["pairs"]
    kit = toy_kit(config)
    other = replace(kit, arrays=replace(kit.arrays, identity="other"))
    assert other.identity(1234)["arrays"] == "other"


def test_the_batch_source_gives_the_batches_of_a_window_from_a_batch_on() -> None:
    config = toy_config()
    spy = Spy(None, [])
    kit = toy_kit(config, spy=spy)
    positions = np.arange(16)  # the data order of window 1: four batches of four pairs
    pairs = toy_pairs()
    with kit.open_batches(1234) as batches:
        batch_list = list(
            batches.window(positions, window=1, first_batch=2, device=torch.device("cpu"))
        )
    assert len(batch_list) == 2  # the batches 2 and 3 of the window
    assert [call[0] for call in spy.calls] == [6, 7]  # the global steps that consume them
    assert spy.calls[0][1] == pairs.caption_row[8:12].tolist()
    assert spy.calls[1][2] == pairs.image_row[12:16].tolist()
    assert (
        batch_list[0]["caption_ids"].shape[0] == 4 and batch_list[0]["image_global"].shape[1] == 512
    )


def test_the_kit_decodes_every_image_of_a_benchmark_with_the_entry_of_that_benchmark() -> None:
    config = toy_config()
    kit = toy_kit(config)
    model = kit.build_model("cpu")
    for name in ("coco", "flickr30k", "nocaps"):
        benchmark = replace(kit.benchmarks[0], spec=benchmark_spec(name))
        rows = kit.decode(model, benchmark)
        assert [row["image_id"] for row in rows] == benchmark.split.image_ids
    unregistered = BenchmarkSpec("cc3m", "CC3M", "test", "karpathy")
    with pytest.raises(ValueError, match="no retrieval entry for the benchmark 'cc3m'"):
        kit.decode(model, replace(kit.benchmarks[0], spec=unregistered))
