"""The data dictionary of stage 05 (training) describes what the stage writes.

The test produces the real files of the stage with the real writers (fakes only for the models and
the metric tools that need Java or a GPU) and compares the tree with the dictionary (see
``fakes.dictionaries``).
"""

from __future__ import annotations

from caption_curation.context import RunContext
from caption_curation.stages import training as training_stage
from caption_curation.stages.captioner_pcmnet import PcmnetStage
from caption_curation.stages.dictionaries import (
    PCMNET_TRAINING_DICTIONARY,
)
from caption_curation.training import pcmnet_kit as pcmnet_kit_module
from caption_curation.utils.io import read_json, read_jsonl
from fakes.dictionaries import (
    DICTIONARY,
    check_fields,
    check_files,
    check_sections,
    fields_of,
)
from fakes.pcmnet_stage import fake_decode, tiny_cpu_config, tiny_kit

OFFICIAL = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")


def test_the_training_dictionary_describes_the_files_of_a_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        PcmnetStage, "fit_kit", lambda self, ctx, method, prepared: tiny_kit(tmp_path)
    )
    monkeypatch.setattr(pcmnet_kit_module, "decode_pcmnet", fake_decode)
    ctx = RunContext(tmp_path, tiny_cpu_config(), "training", "sync")
    summary = training_stage.run(ctx)
    assert summary["fit_rows"][0]["best_step"] in (2, 4)

    assert read_json(ctx.output / DICTIONARY) == PCMNET_TRAINING_DICTIONARY
    matches = check_files(ctx.output, PCMNET_TRAINING_DICTIONARY)
    # two windows, the weights of the best and of the last window, every file of the fit once
    assert len(matches["seed_<seed>/windows/window_<NN>/summary.json"]) == 2
    checked = check_sections(
        ctx.output,
        PCMNET_TRAINING_DICTIONARY,
        matches,
        exhaustive=(
            "summary.json",
            "seed_<seed>/job.json",
            "seed_<seed>/budget.json",
            "seed_<seed>/best.json",
            "seed_<seed>/last.json",
            "seed_<seed>/checkpoints/window-<NN>.weights.pt.json",
            "seed_<seed>/permutation_window_<NN>.json",
            "seed_<seed>/step_events.jsonl",
            "seed_<seed>/windows/window_<NN>/<benchmark>/predictions.jsonl",
            "seed_<seed>/windows/window_<NN>/summary.json",
            "seed_<seed>/window_scores.csv",
            "events.jsonl",
        ),
    )
    assert checked >= 15
    assert len(matches["seed_<seed>/windows/window_<NN>/<benchmark>/scores.npz"]) == 4  # 2 x 2
    assert matches["seed_<seed>/window_scores.csv"] == ["seed_3/window_scores.csv"]
    fit = ctx.output / "seed_3"
    # the nested fields the sections name
    job = read_json(fit / "job.json")
    assert set(job["identity"]) == {"pairs", "budget", "recipe"}
    assert set(job["best"]) == {"benchmark", "window", "step", "CIDEr", "path", "sha256"}
    assert job["last"]["window"] == 2 and job["benchmarks"] == ["coco", "flickr30k"]
    sidecar = read_json(next(iter((fit / "checkpoints").glob("*.pt.json"))))
    check_fields(
        sidecar,
        PCMNET_TRAINING_DICTIONARY["seed_<seed>/checkpoints/window-<NN>.weights.pt.json"],
        "weights sidecar",
        exhaustive=True,
    )
    row = summary["fit_rows"][0]
    check_fields(
        row,
        {
            "seed, steps, windows, own_benchmark, best_window, best_step": "",
            "best_CIDEr, chosen, train_seconds, passes_over_pairs": "",
            "window_seconds, peak_memory_bytes": "",
        },
        "fit row",
        exhaustive=True,
    )
    assert row["chosen"]["flickr30k"] == {"window": 1, "step": 2, "CIDEr": 0.25}
    window = read_json(fit / "windows/window_02/summary.json")
    assert set(window) == {"window", "step", "seconds", "benchmarks"}
    assert set(window["benchmarks"]) == {"coco", "flickr30k"}
    flickr = window["benchmarks"]["flickr30k"]
    assert (flickr["CIDEr"], flickr["images"], flickr["split"]) == (0.25, 2, "test")
    assert set(flickr) == {
        "split",
        "images",
        "CIDEr",
        "decode_seconds",
        "score_seconds",
        "mean_log_probability",
        "eos_rate",
    }
    assert [w["CIDEr"]["flickr30k"] for w in job["windows"]] == [0.25, 0.25]
    event = next(e for e in read_jsonl(ctx.output / "events.jsonl") if e.get("event") == "window")
    assert event["benchmarks"]["flickr30k"]["CIDEr"] == 0.25
    # a window's step events follow the fit's resource readings on the CPU: no CUDA fields
    resources = fields_of(fit / "resource_events.jsonl")
    check_fields(
        resources, PCMNET_TRAINING_DICTIONARY["seed_<seed>/resource_events.jsonl"], "resources"
    )
    assert not any(name.startswith("cuda_") for name in resources)
