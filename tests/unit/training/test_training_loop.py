"""A tiny fit end to end on the CPU, for the kit of each captioner (a ViECap kit and a PCM-Net kit
without a feature store): the results on disk, the data order, the interrupt and the resume (bit
for bit), and what a finished or a changed fit does; then the helpers of the loop."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import signal
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.metrics.coco import CaptionScores
from caption_curation.training.budget import PermutationStream
from caption_curation.training.checkpoints import read_checkpoint
from caption_curation.training.interrupt import TrainingInterrupted
from caption_curation.training.loop import _trim_step_events, train
from caption_curation.utils.event_log import EventLog
from caption_curation.utils.integrity import WarningLog
from caption_curation.utils.io import read_json, read_jsonl
from fakes.fit import Spy, length_scorer, toy_benchmark, toy_pairs
from fakes.pcmnet_fit import toy_pcmnet_kit
from fakes.viecap_fit import toy_config, toy_kit

SEED = 1234
JOB_KEYS = {
    "status",
    "captioner",
    "method",
    "seed",
    "budget",
    "precision",
    "steps",
    "physical_steps",
    "train_seconds",
    "pairs",
    "passes_over_pairs",
    "identity",
    "benchmarks",
    "own_benchmark",
    "windows",
    "best",
    "last",
    "window_decode_seconds",
    "protocol_sha256",
}
EVENT_KEYS = {
    "step",
    "cursor",
    "loss",
    "learning_rate",
    "gradient_norm",
    "step_seconds",
    "window",
    "loader_wait_seconds",
}
TIMINGS = ("step_seconds", "loader_wait_seconds")


@pytest.fixture(params=["viecap", "pcmnet"])
def make_kit(request):
    """The kit factory of one captioner: ``make_kit(config, spy=, scorer=, steps=, pairs=)``."""
    return toy_kit if request.param == "viecap" else toy_pcmnet_kit


@pytest.fixture
def fake_clock(monkeypatch):
    """Every call of ``time.perf_counter`` is one second later than the one before: the timings in
    the checkpoints of two fits are then equal, so that their files can be compared."""
    counter = itertools.count()
    monkeypatch.setattr(time, "perf_counter", lambda: float(next(counter)))


def fit(
    directory,
    make_kit,
    *,
    config=None,
    kit=None,
    seed: int = SEED,
    protocol_sha256: str | None = None,
    **kit_arguments,
) -> dict:
    config = config or toy_config()
    kit = kit or make_kit(config, **kit_arguments)
    events = EventLog(directory.parent / "events.jsonl", max_records=1)
    return train(
        kit,
        directory,
        seed=seed,
        events=events,
        protocol_sha256=protocol_sha256,
    )


def step_events(directory) -> list[dict]:
    """The step events without the wall-clock fields."""
    rows = list(read_jsonl(directory / "step_events.jsonl"))
    return [{k: v for k, v in row.items() if k not in TIMINGS} for row in rows]


def weights_payload(directory, which: str = "last") -> dict:
    """The weights file of the fit's ``best`` or ``last`` window."""
    pointer = read_json(directory / f"{which}.json")
    return read_checkpoint(directory / pointer["path"], pointer["sha256"], what="", repair="")


def content_digest(value) -> str:
    """SHA-256 of the content of a checkpoint payload: the bytes of every tensor and array, the
    other values by their text, the keys of a dictionary in order. (Two files of equal content
    need not be equal bytes: pickle lays out objects that share a memory differently after a
    load.)"""
    digest = hashlib.sha256()

    def feed(item) -> None:
        if torch.is_tensor(item):
            digest.update(repr((item.dtype, tuple(item.shape))).encode())
            digest.update(
                item.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )
        elif isinstance(item, np.ndarray):
            digest.update(repr((item.dtype, item.shape)).encode() + item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                digest.update(repr(key).encode())
                feed(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"{type(item).__name__}{len(item)}".encode())
            for entry in item:
                feed(entry)
        else:
            digest.update(repr(item).encode())

    feed(value)
    return digest.hexdigest()


def test_a_job_records_the_protocol_record_the_fit_was_trained_under(tmp_path, make_kit) -> None:
    job = fit(tmp_path / "seed_1234", make_kit, protocol_sha256="ab" * 32)
    assert job["protocol_sha256"] == "ab" * 32
    assert read_json(tmp_path / "seed_1234/job.json")["protocol_sha256"] == "ab" * 32
    assert fit(tmp_path / "seed_7", make_kit, seed=7)["protocol_sha256"] is None  # a smoke fit


def test_a_tiny_fit_writes_the_results_of_a_fit(tmp_path, make_kit) -> None:
    directory = tmp_path / "seed_1234"
    config = toy_config()
    kit = make_kit(config)
    job = fit(directory, make_kit, config=config, kit=kit)
    assert read_json(directory / "job.json") == job
    assert set(job) == JOB_KEYS and job["status"] == "complete"
    assert job["captioner"] == kit.captioner and job["identity"] == kit.identity(SEED)
    assert (job["method"], job["seed"], job["steps"], job["physical_steps"]) == (
        "repair",
        SEED,
        8,
        8,
    )
    rows = list(read_jsonl(directory / "step_events.jsonl"))
    batch = rows[0]["cursor"]  # the samples of a step: 4 for ViECap, 2 rows for the fake PCM-Net
    assert job["pairs"] == 20 and job["passes_over_pairs"] == pytest.approx(8 * batch / 20)
    assert job["budget"]["total_steps"] == 8 and job["budget"]["milestones"] == [4, 8]
    assert {"pairs", "budget", "recipe"} <= set(job["identity"])
    assert (job["benchmarks"], job["own_benchmark"]) == (["coco"], "coco")
    assert [(row["window"], row["step"]) for row in job["windows"]] == [(1, 4), (2, 8)]
    assert all(set(row["CIDEr"]) == {"coco"} for row in job["windows"])

    assert [row["step"] for row in rows] == list(range(1, 9))
    assert all(set(row) == EVENT_KEYS for row in rows)
    assert [row["window"] for row in rows] == [1] * 4 + [2] * 4
    assert [row["cursor"] for row in rows] == [batch * step for step in range(1, 9)]
    # one reading per checkpoint, and a checkpoint is committed at the end of every window only
    assert [row["step"] for row in read_jsonl(directory / "resource_events.jsonl")] == [4, 8]

    for window in (1, 2):
        window_directory = directory / f"windows/window_{window:02d}"
        summary = read_json(window_directory / "summary.json")
        assert summary["step"] == 4 * window and set(summary["benchmarks"]) == {"coco"}
        assert {path.name for path in window_directory.iterdir()} == {"coco", "summary.json"}
        prediction = next(read_jsonl(window_directory / "coco/predictions.jsonl"))
        assert set(prediction) == {
            "image_id",
            "caption",
            "token_ids",
            "log_probability",
            "eos_reached",
        }
        assert (window_directory / "coco/scores.npz").is_file()
    assert job["window_decode_seconds"] > 0
    scores = [row["CIDEr"]["coco"] for row in job["windows"]]
    best = job["best"]
    assert (best["benchmark"], best["CIDEr"]) == ("coco", max(scores))
    assert best["window"] == scores.index(max(scores)) + 1  # a tie keeps the earlier window
    assert read_json(directory / "best.json") == best
    assert read_json(directory / "last.json") == job["last"]
    assert (job["last"]["window"], job["last"]["step"]) == (2, 8)
    assert (directory / "permutation_window_00.npy").is_file()
    assert (directory / "permutation_window_01.json").is_file()
    assert read_json(directory / "budget.json") == job["budget"]
    assert (directory / ".lock").is_file()
    # a completed fit keeps the weights of its best and last window, never a resumable state
    kept = {path.name for path in (directory / "checkpoints").glob("*.pt")}
    assert kept == {Path(best["path"]).name, Path(job["last"]["path"]).name}
    assert not (directory / "latest.json").exists()
    for pointer in (best, job["last"]):
        weights = weights_payload(directory, "best" if pointer is best else "last")
        assert weights["kind"] == "weights" and weights["step"] == pointer["step"]
    events = list(read_jsonl(directory.parent / "events.jsonl"))
    assert [(row["event"], row["window"]) for row in events] == [("window", 1), ("window", 2)]


def test_the_batches_follow_the_persisted_data_order_and_the_step_numbers_count_from_zero(
    tmp_path, make_kit
) -> None:
    config = toy_config()
    spy = Spy(None, [])
    kit = make_kit(config, spy=spy)
    directory = tmp_path / "seed_1234"
    fit(directory, make_kit, config=config, kit=kit)
    pairs = toy_pairs()
    assert [call[0] for call in spy.calls] == list(range(8))
    stream = PermutationStream(directory, len(pairs), SEED, kit.budget)
    for window in (0, 1):
        order = np.asarray(stream.window(window))
        for local in range(4):
            step, captions, images = spy.calls[window * 4 + local]
            chosen = order[local * 4 : (local + 1) * 4]
            assert captions == pairs.caption_row[chosen].tolist()
            assert images == pairs.image_row[chosen].tolist()
            assert step == window * 4 + local


def test_a_finished_fit_is_returned_without_building_a_trainer(
    tmp_path, make_kit, monkeypatch
) -> None:
    config = toy_config()
    kit = make_kit(config)
    job = fit(tmp_path / "seed_1234", make_kit, config=config, kit=kit)

    def forbidden(self, seed, identity):
        raise AssertionError("a finished fit builds no trainer")

    monkeypatch.setattr(type(kit), "build_trainer", forbidden)
    assert fit(tmp_path / "seed_1234", make_kit, config=config, kit=kit) == job
    (tmp_path / "seed_1234" / ".lock").unlink()
    assert fit(tmp_path / "seed_1234", make_kit, config=config, kit=kit) == job  # read, not locked


def test_a_finished_fit_read_with_other_inputs_only_warns(tmp_path, make_kit) -> None:
    config = toy_config()
    job = fit(tmp_path / "seed_1234", make_kit, config=config)
    WarningLog.bind(tmp_path / "warnings.jsonl")
    try:
        kit = replace(make_kit(config), pairs=toy_pairs(24))  # other pairs, the same budget
        assert fit(tmp_path / "seed_1234", make_kit, config=config, kit=kit) == job
    finally:
        WarningLog.bind(None)
    rows = [json.loads(line) for line in (tmp_path / "warnings.jsonl").read_text().splitlines()]
    assert [(row["kind"], row["key"]) for row in rows] == [("training_input", "pairs")]


def draws_from_every_random_stream(decode):
    """``decode`` followed by draws from the global torch, numpy and python streams, as a decode
    that samples (or a dropout layer left in training mode) would make."""

    def noisy(self, model, benchmark):
        captions = decode(self, model, benchmark)
        torch.rand(17)
        np.random.rand(5)  # noqa: NPY002 -- the legacy global stream is the point
        random.random()
        return captions

    return noisy


def test_what_the_windows_score_never_changes_how_the_fit_trains(
    tmp_path, make_kit, monkeypatch
) -> None:
    """Two fits whose scorers disagree about every window and whose decodes use the random streams
    differently (the second draws from all three): the same step events, data order and last
    weights, bit for bit; only the window that is kept as the best may differ. Training draws from
    the global streams too (dropout), so a decode that leaves them moved changes the next steps."""
    rng = np.random.default_rng(0)

    def chaotic(predictions, references):
        ids = list(predictions)
        return CaptionScores(ids, {"CIDEr": float(rng.random())}, {"CIDEr": np.zeros(len(ids))})

    config = toy_config()
    plain = fit(tmp_path / "plain" / "seed_1234", make_kit, config=config)
    kit = make_kit(config, scorer=chaotic)
    with monkeypatch.context() as patch:
        patch.setattr(type(kit), "decode", draws_from_every_random_stream(type(kit).decode))
        other = fit(tmp_path / "other" / "seed_1234", make_kit, config=config, kit=kit)
    one, two = tmp_path / "plain" / "seed_1234", tmp_path / "other" / "seed_1234"
    assert plain["windows"] != other["windows"]
    assert step_events(one) == step_events(two)
    for window in (0, 1):
        name = f"permutation_window_{window:02d}.npy"
        assert (one / name).read_bytes() == (two / name).read_bytes()
    first, second = weights_payload(one), weights_payload(two)
    assert content_digest(first["model"]) == content_digest(second["model"])
    assert plain["last"]["sha256"] == other["last"]["sha256"]


def test_a_fit_decodes_every_benchmark_of_its_kit_and_keeps_the_weights_of_the_own_best(
    tmp_path, make_kit
) -> None:
    """The weights kept as best are those of the own benchmark; the others are only recorded."""
    config = toy_config()
    scores = {"coco": iter([0.2, 0.9]), "flickr30k": iter([0.8, 0.1]), "nocaps": iter([0.5, 0.4])}

    def named(name):
        def scorer(predictions, references):
            ids = list(predictions)
            return CaptionScores(ids, {"CIDEr": next(scores[name])}, {"CIDEr": np.zeros(len(ids))})

        return scorer

    subset_scores = iter([0.3, 0.6])

    def subset_scorer(predictions, references):
        ids = list(predictions)
        return CaptionScores(ids, {"CIDEr": next(subset_scores)}, {"CIDEr": np.zeros(len(ids))})

    kit = replace(
        make_kit(config),
        benchmarks=(
            toy_benchmark(named("coco")),
            toy_benchmark(named("flickr30k"), name="flickr30k"),
            toy_benchmark(
                named("nocaps"),
                name="nocaps",
                images=6,
                subsets={"in": [0, 1]},
                subset_scorer=subset_scorer,
            ),
        ),
    )
    job = fit(tmp_path / "seed_1234", make_kit, config=config, kit=kit)
    assert job["benchmarks"] == ["coco", "flickr30k", "nocaps"] and job["own_benchmark"] == "coco"
    assert [row["CIDEr"] for row in job["windows"]] == [
        {"coco": 0.2, "flickr30k": 0.8, "nocaps": 0.5, "nocaps-in": 0.3},
        {"coco": 0.9, "flickr30k": 0.1, "nocaps": 0.4, "nocaps-in": 0.6},
    ]
    assert (job["best"]["window"], job["best"]["benchmark"]) == (2, "coco")  # flickr30k peaks at 1
    assert job["last"]["window"] == 2
    window = read_json(tmp_path / "seed_1234/windows/window_01/summary.json")
    assert window["benchmarks"]["nocaps"]["subsets"]["in"] == {"images": 2, "CIDEr": 0.3}
    for name in ("coco", "flickr30k", "nocaps"):
        assert (tmp_path / "seed_1234/windows/window_02" / name / "predictions.jsonl").is_file()


# --------------------------------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------------------------------


def interrupt_at(step: int, spy: Spy) -> None:
    """The user presses Ctrl-C while the batch of ``step`` is being built."""
    spy.at_step = step
    spy.callback = lambda: os.kill(os.getpid(), signal.SIGINT)


def crash_at(step: int, spy: Spy) -> None:
    """The process dies while the batch of ``step`` is being built (no stop request, no checkpoint
    of the steps since the last one)."""

    def die() -> None:
        raise RuntimeError("killed")

    spy.at_step, spy.callback = step, die


def crash_in_validation():
    """A scorer that fails once, at the first window's validation."""
    calls = []

    def scorer(predictions, references):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("killed during validation")
        return length_scorer(predictions, references)

    return scorer


@pytest.mark.parametrize("how", ["ctrl-c", "kill mid-window", "kill in validation"])
def test_a_resumed_fit_equals_an_uninterrupted_one_bit_for_bit(
    tmp_path, fake_clock, make_kit, how
) -> None:
    config = toy_config()
    reference = tmp_path / "uninterrupted" / "seed_1234"
    job = fit(reference, make_kit, config=config)

    directory = tmp_path / "resumed" / "seed_1234"
    spy = Spy(None, [])
    scorer = length_scorer
    if how == "ctrl-c":
        interrupt_at(4, spy)  # the first step of window 2: a checkpoint at step 5, not a window end
    elif how == "kill mid-window":
        crash_at(5, spy)  # the last checkpoint is the one of the window end (step 4)
    else:
        scorer = crash_in_validation()
    first = make_kit(config, spy=spy, scorer=scorer)
    expected = {"ctrl-c": TrainingInterrupted, "kill mid-window": RuntimeError}
    with pytest.raises(expected.get(how, RuntimeError)):
        fit(directory, make_kit, config=config, kit=first)
    assert not (directory / "job.json").exists()
    if how == "ctrl-c":
        assert read_json(directory / "latest.json")["step"] == 5
        assert [row["step"] for row in read_jsonl(directory / "step_events.jsonl")] == [
            *range(1, 6)
        ]

    spy = Spy(None, [])
    resumed = fit(directory, make_kit, config=config, kit=make_kit(config, spy=spy))
    if how == "ctrl-c":  # every step ran once: the resume goes on at the step after the stop
        assert [call[0] for call in spy.calls] == [5, 6, 7]

    assert resumed["windows"] == job["windows"] and resumed["best"] == job["best"]
    assert resumed["last"] == job["last"]
    assert (resumed["steps"], resumed["physical_steps"]) == (8, 8)
    assert resumed["passes_over_pairs"] == job["passes_over_pairs"]
    assert resumed["identity"] == job["identity"] and resumed["train_seconds"] == 8.0
    rows = step_events(directory)
    assert [row["step"] for row in rows] == list(range(1, 9))  # every step once, none lost
    assert rows == step_events(reference)  # the same losses, norms and rates, bit for bit
    assert read_json(directory / "best.json") == read_json(reference / "best.json")
    for which in ("best", "last"):  # the weights of both kept windows, bit for bit
        one, two = weights_payload(directory, which), weights_payload(reference, which)
        assert all(torch.equal(one["model"][k], two["model"][k]) for k in two["model"])
        assert content_digest(one) == content_digest(two)
    for window in (1, 2):
        one = (directory / f"windows/window_{window:02d}/coco/predictions.jsonl").read_bytes()
        two = (reference / f"windows/window_{window:02d}/coco/predictions.jsonl").read_bytes()
        assert one == two


def fail_once(monkeypatch, name: str) -> None:
    """The first call of ``training.loop.<name>`` raises (a kill at that point), later ones work."""
    from caption_curation.training import loop

    original = getattr(loop, name)
    calls = []

    def killed(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(f"killed in {name}")
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, name, killed)


@pytest.mark.parametrize("name", ["update_best", "finish_checkpoints"])
def test_a_fit_killed_between_a_window_and_its_weights_resumes_to_the_same_result(
    tmp_path, fake_clock, make_kit, monkeypatch, name
) -> None:
    """After the window's summary and before the weights (or the pointer) of the best or of the
    last window: the resume reads the finished window back and writes them, nothing else."""
    config = toy_config()
    job = fit(tmp_path / "reference" / "seed_1234", make_kit, config=config)
    fail_once(monkeypatch, name)
    directory = tmp_path / "killed" / "seed_1234"
    with pytest.raises(RuntimeError, match=f"killed in {name}"):
        fit(directory, make_kit, config=config)
    assert not (directory / "job.json").exists()
    resumed = fit(directory, make_kit, config=config)
    assert (resumed["windows"], resumed["best"], resumed["last"]) == (
        job["windows"],
        job["best"],
        job["last"],
    )
    assert step_events(directory) == step_events(tmp_path / "reference" / "seed_1234")
    for which in ("best", "last"):
        one = weights_payload(directory, which)
        two = weights_payload(tmp_path / "reference" / "seed_1234", which)
        assert content_digest(one["model"]) == content_digest(two["model"])


def kept_files(directory) -> list[str]:
    return sorted(path.name for path in (directory / "checkpoints").iterdir())


def test_a_fit_killed_after_its_job_record_never_starts_over_and_its_states_go_on_the_next_start(
    tmp_path, make_kit, monkeypatch
) -> None:
    """``job.json`` is written before the states are deleted: a kill between them leaves the state
    behind (about 2 GB for ViECap), never a fit that starts over; the next start returns the
    finished fit and deletes the leftover."""
    config = toy_config()
    fail_once(monkeypatch, "release_states")
    directory = tmp_path / "seed_1234"
    with pytest.raises(RuntimeError, match="killed in release_states"):
        fit(directory, make_kit, config=config)
    job = read_json(directory / "job.json")
    assert job["status"] == "complete" and (directory / "latest.json").is_file()
    assert any(name.startswith("step-") for name in kept_files(directory))
    assert fit(directory, make_kit, config=config) == job  # read back, not trained again
    assert not (directory / "latest.json").exists()
    named = {Path(job[which]["path"]).name for which in ("best", "last")}
    assert kept_files(directory) == sorted(named | {f"{name}.json" for name in named})
    assert fit(directory, make_kit, config=config) == job  # and again, now without a state


def test_weights_a_kill_left_beside_the_best_and_last_window_go_with_the_states(
    tmp_path, make_kit, monkeypatch
) -> None:
    """Every window beats the one before: the old best's weights are deleted after ``best.json``
    moves, and a kill in between leaves them, named by nothing, until the fit is complete."""
    from caption_curation.training import checkpoints

    config = toy_config(windows=3)
    values = iter([1.0, 2.0, 3.0])

    def rising(predictions, references):
        ids = list(predictions)
        return CaptionScores(ids, {"CIDEr": next(values)}, {"CIDEr": np.zeros(len(ids))})

    removed = checkpoints._remove

    def killed_once(path):
        if path.name.startswith("window-") and not killed_once.done:
            killed_once.done = True
            raise RuntimeError("killed after best.json moved")
        removed(path)

    killed_once.done = False
    directory = tmp_path / "seed_1234"
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "_remove", killed_once)
        with pytest.raises(RuntimeError, match=r"killed after best\.json moved"):
            fit(directory, make_kit, config=config, scorer=rising)
    assert "window-01.weights.pt" in kept_files(directory)  # best.json already names window 2
    job = fit(directory, make_kit, config=config, scorer=rising)
    assert (job["best"]["window"], job["last"]["window"]) == (3, 3)
    assert kept_files(directory) == ["window-03.weights.pt", "window-03.weights.pt.json"]


def test_a_resumed_fit_does_not_write_the_weights_of_a_window_it_passes_again(
    tmp_path, make_kit
) -> None:
    """Window 1 is the best and the fit stops inside window 2: the resume passes window 1 again
    with the trainer at a later step and keeps its weights as they are."""
    config = toy_config()
    descending = iter([5.0, 1.0, 5.0, 1.0])  # one value per window, per fit

    def scorer(predictions, references):
        ids = list(predictions)
        return CaptionScores(ids, {"CIDEr": next(descending)}, {"CIDEr": np.zeros(len(ids))})

    directory = tmp_path / "seed_1234"
    spy = Spy(None, [])
    interrupt_at(5, spy)  # inside window 2, after window 1's weights were written
    with pytest.raises(TrainingInterrupted):
        fit(directory, make_kit, config=config, kit=make_kit(config, spy=spy, scorer=scorer))
    weights = directory / "checkpoints/window-01.weights.pt"
    before = weights.read_bytes()
    job = fit(directory, make_kit, config=config, scorer=scorer)
    assert (job["best"]["window"], job["last"]["window"]) == (1, 2)
    assert weights.read_bytes() == before
    assert sorted(path.name for path in (directory / "checkpoints").glob("*.pt")) == [
        "window-01.weights.pt",
        "window-02.weights.pt",
    ]


def test_two_uninterrupted_fits_write_the_same_checkpoint_files(
    tmp_path, fake_clock, make_kit
) -> None:
    fit(tmp_path / "one" / "seed_1234", make_kit)
    fit(tmp_path / "two" / "seed_1234", make_kit)
    pointers = [read_json(tmp_path / name / "seed_1234" / "last.json") for name in ("one", "two")]
    assert pointers[0]["sha256"] == pointers[1]["sha256"]
    fits = [fit(tmp_path / name / "seed_4321", make_kit, seed=4321) for name in ("one", "two")]
    assert (
        fits[0]["identity"]["recipe"]
        != read_json(tmp_path / "one/seed_1234/job.json")["identity"]["recipe"]
    )  # the seed is part of the recipe
    assert read_json(tmp_path / "one/seed_4321/last.json")["sha256"] != pointers[0]["sha256"]


# --------------------------------------------------------------------------------------------------
# The helpers of the loop
# --------------------------------------------------------------------------------------------------


def test_a_resumed_fit_keeps_each_step_event_once_and_drops_a_torn_line(tmp_path):
    path = tmp_path / "step_events.jsonl"
    lines = [json.dumps({"step": step, "loss": 1.0}) for step in range(1, 21)]
    path.write_text("\n".join(lines) + '\n{"step": 21, "lo')
    _trim_step_events(path, 16)
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == list(
        range(1, 17)
    )
    _trim_step_events(path, 16)  # nothing to drop: untouched
    assert len(path.read_text().splitlines()) == 16


def test_a_single_sigint_asks_for_a_stop_after_the_step():
    from caption_curation.training.interrupt import StopRequest

    with StopRequest() as stop:
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.requested
