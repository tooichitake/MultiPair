"""The batch runner: seeds, canonical JPEGs, sharded records, budget and crash recovery (CPU)."""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image, JpegImagePlugin

from caption_curation.generation.publish import is_fatal
from caption_curation.generation.request import GenerationRequest, attempt_seed
from caption_curation.generation.runner import generate_images
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import read_json, read_records, shard_paths
from fakes.generation import (
    FakePipeline,
    factory_for,
    flux_settings,
    plain_execution,
    refusing_factory,
    sd14_initial_settings,
)


def slot_rows(out_dir: Path) -> list[dict]:
    """Issued slots joined with their outcomes ("open" without one), in slot order."""
    records = out_dir / "records"
    outcomes = {row["slot"]: row for row in read_records(records, "outcome")}
    rows = []
    for issued in read_records(records, "issued"):
        outcome = outcomes.get(issued["slot"], {"status": "open"})
        rows.append({**issued, **{k: v for k, v in outcome.items() if k != "path"}})
    return sorted(rows, key=lambda row: row["slot"])


def legacy_r17_seed(caption_id: str, original_caption: str, settings: dict, attempt: int) -> int:
    """Copied verbatim from r17 ``generation/runner.py::_new_attempt_receipt`` (reference)."""
    seed_inputs = {
        "caption_id": caption_id,
        "caption": original_caption,
        "phase": settings["attempt_policy"],
        "base_seed": settings["base_seed"],
        "model_revision": settings["model_revision"],
        "attempt_index": attempt,
    }
    seed_digest = sha256(json.dumps(seed_inputs, sort_keys=True).encode()).hexdigest()
    return (settings["base_seed"] + int(seed_digest[:15], 16)) % 2**63


def make_requests(
    count: int, *, attempt: int = 0, instruction: bool = False
) -> list[GenerationRequest]:
    requests = []
    for index in range(count):
        caption = f"a dog number {index} sitting on a red sofa"
        prompt = f"An ordinary photo: dog {index} on a sofa" if instruction else caption
        requests.append(
            GenerationRequest(
                key=f"{index}:{attempt + 1}",
                caption_id=f"caption:{index:04d}",
                caption=caption,
                prompt=prompt,
                attempt=attempt,
            )
        )
    return requests


def run(tmp_path: Path, requests, pipe, *, name: str = "job", settings=None, **options):
    options.setdefault("execution", plain_execution())
    return generate_images(
        requests,
        tmp_path / name,
        settings=settings or flux_settings(),
        root=tmp_path,
        cache_dir=tmp_path / "cache",
        pipeline_factory=factory_for(pipe, tmp_path / "snapshot"),
        **options,
    )


# --------------------------------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("attempt", [0, 1, 2])
def test_seed_formula_equals_r17(attempt: int) -> None:
    settings = asdict(flux_settings())
    for caption_id, caption in [
        ("caption:1", "A man riding a wave on top of a surfboard."),
        ("caption:2", "Ein Hund läuft über die Wiese – schnell"),  # noqa: RUF001  (an en dash)
    ]:
        expected = legacy_r17_seed(caption_id, caption, settings, attempt)
        actual = attempt_seed(
            caption_id,
            caption,
            phase=settings["attempt_policy"],
            base_seed=settings["base_seed"],
            model_revision=settings["model_revision"],
            attempt_index=attempt,
        )
        assert actual == expected


def test_pipeline_receives_r17_seeds_and_the_request_prompt(tmp_path: Path) -> None:
    requests = make_requests(3, attempt=1, instruction=True)
    pipe = FakePipeline()
    outcome = run(tmp_path, requests, pipe)
    settings = asdict(flux_settings())
    expected = [legacy_r17_seed(r.caption_id, r.caption, settings, 1) for r in requests]
    assert [seed for call in pipe.calls for seed in call["seeds"]] == expected
    assert [p for call in pipe.calls for p in call["prompt"]] == [r.prompt for r in requests]
    assert [image["seed"] for image in outcome.images] == expected
    call = pipe.calls[0]
    assert call["num_inference_steps"] == 4 and "guidance_scale" not in call
    assert call["num_images_per_prompt"] == 1 and call["output_type"] == "pil"
    assert call["max_sequence_length"] == 256


# --------------------------------------------------------------------------------------------------
# Pixels and records
# --------------------------------------------------------------------------------------------------


def test_images_are_canonical_jpegs_with_in_memory_hashes(tmp_path: Path) -> None:
    outcome = run(tmp_path, make_requests(5), FakePipeline())
    assert (outcome.issued, outcome.completed, outcome.failed, outcome.pending) == (5, 5, 0, 0)
    for image in outcome.images:
        path = tmp_path / image["path"]
        assert path.parent == tmp_path / "job" / "images"
        assert path.name.startswith(f"{image['slot']:08d}-")
        assert path.name.endswith(image["image_id"].split(":")[1][:16] + ".jpg")
        assert sha256(path.read_bytes()).hexdigest() == image["sha256"]
        with Image.open(path) as persisted:
            assert persisted.format == "JPEG" and persisted.mode == "RGB"
            assert persisted.size == (64, 64)
            assert JpegImagePlugin.get_sampling(persisted) == 0  # 4:4:4
    records = tmp_path / "job" / "records"
    receipts = [p for p in records.glob("*.json") if not p.name.endswith(".rows.json")]
    assert not receipts, "no per-slot JSON receipts (only the shard row indexes)"
    assert len(shard_paths(records, "issued")) == 3  # one reservation shard per batch
    assert sum(1 for _ in read_records(records, "outcome")) == 5
    assert read_json(tmp_path / "job" / "ledger.json")["complete"] == 5
    assert read_json(tmp_path / "job" / "model.json")["pipeline_class"] == "FakePipeline"


def test_writer_overlap_publishes_identical_images(tmp_path: Path) -> None:
    requests = make_requests(7)
    plain = run(tmp_path, requests, FakePipeline(), name="plain")
    overlapped = run(
        tmp_path,
        requests,
        FakePipeline(),
        name="overlap",
        execution=plain_execution(writer_overlap=True),
    )
    assert [(i["key"], i["seed"], i["sha256"], i["image_id"]) for i in plain.images] == [
        (i["key"], i["seed"], i["sha256"], i["image_id"]) for i in overlapped.images
    ]


def test_safety_flag_fails_only_that_slot(tmp_path: Path) -> None:
    requests = make_requests(4)
    flagged = requests[1].prompt
    outcome = run(tmp_path, requests, FakePipeline(flagged=lambda prompt, seed: prompt == flagged))
    assert (outcome.completed, outcome.failed, outcome.issued) == (3, 1, 4)
    rows = {row["key"]: row for row in slot_rows(tmp_path / "job")}
    assert rows[requests[1].key]["status"] == "failed" and rows[requests[1].key]["nsfw"] is True
    assert rows[requests[0].key]["nsfw"] is False
    assert not (tmp_path / rows[requests[1].key]["path"]).exists()


# --------------------------------------------------------------------------------------------------
# Errors, budget and recovery
# --------------------------------------------------------------------------------------------------


def test_classification_of_errors() -> None:
    assert not is_fatal(RuntimeError("prompt rejected by the tokenizer"))
    assert not is_fatal(ValueError("bad pixels"))
    assert is_fatal(RuntimeError("CUDA error: an illegal memory access"))
    assert is_fatal(RuntimeError("torch._dynamo hit config.recompile_limit"))
    assert is_fatal(MemoryError())
    assert is_fatal(TypeError("unexpected keyword"))
    assert is_fatal(OSError(28, "No space left on device"))
    assert is_fatal(KeyboardInterrupt())


def test_per_batch_error_is_charged_and_the_job_continues(tmp_path: Path) -> None:
    pipe = FakePipeline(failures={0: RuntimeError("prompt rejected")})
    outcome = run(tmp_path, make_requests(4), pipe)
    assert (outcome.issued, outcome.completed, outcome.failed, outcome.uncertain) == (4, 2, 2, 0)
    failed_keys = {row["key"] for row in outcome.rows if row["status"] != "complete"}
    assert failed_keys == {"0:1", "1:1"}
    assert len(pipe.calls) == 2


def test_fatal_error_stops_and_its_slots_stay_charged(tmp_path: Path) -> None:
    requests = make_requests(4)
    with pytest.raises(RuntimeError, match="CUDA"):
        run(tmp_path, requests, FakePipeline(failures={0: RuntimeError("CUDA out of memory")}))
    rows = slot_rows(tmp_path / "job")
    assert [row["status"] for row in rows] == ["failed", "failed"]
    resumed = run(tmp_path, requests, FakePipeline())
    assert (resumed.issued, resumed.completed, resumed.failed) == (4, 2, 2)
    assert {row["key"] for row in resumed.rows if row["status"] != "complete"} == {"0:1", "1:1"}


def test_interrupted_batch_is_drawn_again_under_its_own_slot(tmp_path: Path) -> None:
    requests = make_requests(6)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, requests, FakePipeline(failures={1: KeyboardInterrupt()}))
    open_rows = [row for row in slot_rows(tmp_path / "job") if row["status"] == "open"]
    assert [row["key"] for row in open_rows] == ["2:1", "3:1"]
    pipe = FakePipeline()
    resumed = run(tmp_path, requests, pipe)
    # no new slot, no attempt used: the killed slots keep their seed, path and image id
    assert (resumed.issued, resumed.completed, resumed.uncertain, resumed.pending) == (6, 6, 0, 0)
    assert [p for call in pipe.calls for p in call["prompt"]] == [r.prompt for r in requests[2:]]
    reference = run(tmp_path / "other", requests, FakePipeline())
    assert {i["image_id"]: i["sha256"] for i in resumed.images} == {
        i["image_id"]: i["sha256"] for i in reference.images
    }


def test_restart_completes_published_slots_and_draws_the_rest_again(tmp_path: Path) -> None:
    requests = make_requests(4)
    first = run(tmp_path, requests, FakePipeline())
    # Simulate a hard crash after publication but before the outcomes were committed.
    for path in shard_paths(tmp_path / "job" / "records", "outcome"):
        path.unlink()
    (tmp_path / first.images[1]["path"]).unlink()
    pipe = FakePipeline()
    resumed = run(tmp_path, requests, pipe)
    assert (resumed.issued, resumed.completed, resumed.uncertain) == (4, 4, 0)
    assert len([p for call in pipe.calls for p in call["prompt"]]) == 1  # only the lost picture
    assert [image["sha256"] for image in resumed.images] == [
        image["sha256"] for image in first.images
    ]
    assert sum(bool(image.get("recovered")) for image in resumed.images) == 3


def test_restart_rejects_a_corrupt_image_and_draws_it_again(tmp_path: Path) -> None:
    requests = make_requests(2)
    first = run(tmp_path, requests, FakePipeline())
    for path in shard_paths(tmp_path / "job" / "records", "outcome"):
        path.unlink()
    (tmp_path / first.images[0]["path"]).write_bytes(b"not a jpeg")
    resumed = run(tmp_path, requests, FakePipeline())
    assert (resumed.completed, resumed.uncertain) == (2, 0)


def test_resume_with_different_requests_is_refused(tmp_path: Path) -> None:
    run(tmp_path, make_requests(3), FakePipeline())
    with pytest.raises(IntegrityError, match="requests"):
        run(tmp_path, make_requests(3, instruction=True), FakePipeline())


def test_complete_job_does_not_load_the_pipeline_again(tmp_path: Path) -> None:
    requests = make_requests(3)
    first = run(tmp_path, requests, FakePipeline())
    again = generate_images(
        requests,
        tmp_path / "job",
        settings=flux_settings(),
        execution=plain_execution(),
        root=tmp_path,
        cache_dir=tmp_path / "cache",
        pipeline_factory=refusing_factory,
    )
    assert again.images == first.images


def test_a_reference_image_is_refused(tmp_path: Path) -> None:
    request = GenerationRequest("x", "caption:x", "x", "x", 0, reference="ref.jpg")
    with pytest.raises(ValueError, match="reference image is not supported"):
        run(tmp_path, [request], FakePipeline())


def test_duplicate_caption_ids_are_refused(tmp_path: Path) -> None:
    requests = make_requests(2)
    twin = GenerationRequest("twin", requests[0].caption_id, "x", "x", 0)
    with pytest.raises(ValueError, match="unique caption IDs"):
        run(tmp_path, [*requests, twin], FakePipeline())


# --------------------------------------------------------------------------------------------------
# Initial-pool policy (SD1.4)
# --------------------------------------------------------------------------------------------------


def test_initial_policy_retries_inside_the_partition_then_stops_on_exhaustion(
    tmp_path: Path,
) -> None:
    captions = [f"caption {index}" for index in range(6)]
    requests = [
        GenerationRequest(
            key=f"c{index}", caption_id=f"c{index}", caption=text, prompt=text, attempt=0
        )
        for index, text in enumerate(captions)
    ]
    seen: dict[str, int] = {}

    def flagged(prompt: str, seed: int) -> bool:
        seen[prompt] = seen.get(prompt, 0) + 1
        if prompt == "caption 1":
            return seen[prompt] <= 2  # succeeds on its third attempt
        return prompt == "caption 3"  # never succeeds

    pipe = FakePipeline(flagged=flagged)
    settings = sd14_initial_settings()
    outcome = run(tmp_path, requests, pipe, settings=settings, stop_on_exhaustion=True)
    assert [len(call["prompt"]) for call in pipe.calls] == [2, 1, 1, 2, 1, 1]
    assert outcome.exhausted_caption_ids == ("c3",)
    assert (outcome.issued, outcome.completed, outcome.pending) == (8, 3, 2)
    by_caption = {image["caption_id"]: image for image in outcome.images}
    assert sorted(by_caption) == ["c0", "c1", "c2"]
    reference = asdict(settings)
    assert by_caption["c1"]["attempt_index"] == 2
    assert by_caption["c1"]["seed"] == legacy_r17_seed("c1", "caption 1", reference, 2)
    assert by_caption["c0"]["seed"] == legacy_r17_seed("c0", "caption 0", reference, 0)
    # The stopped pool keeps its exact state; a rerun issues nothing new.
    again = run(tmp_path, requests, FakePipeline(), settings=settings, stop_on_exhaustion=True)
    assert (again.issued, again.exhausted_caption_ids) == (8, ("c3",))


def test_initial_policy_completes_every_caption(tmp_path: Path) -> None:
    requests = [
        GenerationRequest(
            key=f"c{i}", caption_id=f"c{i}", caption=f"t{i}", prompt=f"t{i}", attempt=0
        )
        for i in range(5)
    ]
    outcome = run(
        tmp_path,
        requests,
        FakePipeline(),
        settings=sd14_initial_settings(),
        stop_on_exhaustion=True,
    )
    assert (outcome.issued, outcome.completed, outcome.pending) == (5, 5, 0)
    assert outcome.exhausted_caption_ids == ()
