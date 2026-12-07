"""The request and seed of a render, the 4B settings carried by the options, and the isolated
FLUX call (a child that reports its error and never outlives the parent)."""

from __future__ import annotations

import os
import pickle
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import asdict, replace

import pytest

from caption_curation.config import Config, GenerationConfig, GenerationExecutionConfig
from caption_curation.generation.recipes import (
    GenerationExecutionOptions,
)
from caption_curation.generation.request import GenerationRequest
from caption_curation.render.draw import (
    _run_isolated,
    render_generation,
    render_request,
    render_seed,
)
from fakes.paths import REPOSITORY

FP8_4B = (
    "black-forest-labs/FLUX.2-klein-4b-fp8",
    "5b4408e59397a4a37ccb46afe426d8ed86379441",
    "flux-2-klein-4b-fp8.safetensors",
)


# ---- the request and seed of a caption -------------------------------------------------------


def test_a_render_request_is_the_caption_text_drawn_without_a_reference() -> None:
    request = render_request(421902, "caption:abc", "a man rides a horse")
    assert request == GenerationRequest(
        key="421902:1",
        caption_id="caption:abc",
        caption="a man rides a horse",
        prompt="a man rides a horse",
        attempt=0,
        reference="",
    )


def test_the_same_caption_always_gets_the_same_request_and_seed() -> None:
    settings, _ = render_generation(Config())
    first = render_seed(settings, "caption:1", "a dog")
    assert first == render_seed(settings, "caption:1", "a dog")  # in any call, stage or process
    assert render_request(7, "caption:1", "a dog") == render_request(7, "caption:1", "a dog")
    others = {
        render_seed(settings, "caption:2", "a dog"),  # another caption id
        render_seed(settings, "caption:1", "a cat"),  # another text
        render_seed(replace(settings, base_seed=1), "caption:1", "a dog"),
        render_seed(replace(settings, model_revision="0" * 40), "caption:1", "a dog"),
    }
    assert first not in others and len(others) == 4
    assert 0 <= first < 2**63


def test_the_seed_is_the_runners_seed_so_a_drawn_picture_has_the_expected_one() -> None:
    from caption_curation.generation.request import attempt_seed

    settings, _ = render_generation(Config())
    assert render_seed(settings, "caption:1", "a dog") == attempt_seed(
        "caption:1",
        "a dog",
        phase="selective",
        base_seed=1234,
        model_revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
        attempt_index=0,
    )


# ---- the 4B settings --------------------------------------------------------------------------


def test_the_render_recipe_is_the_4b_fp8_text_to_image_recipe() -> None:
    settings, execution = render_generation(Config())
    assert (settings.backend, settings.attempt_policy) == ("flux2klein", "selective")
    assert settings.model_id == "black-forest-labs/FLUX.2-klein-4B"
    assert settings.model_revision == "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    assert (settings.width, settings.height, settings.num_inference_steps) == (512, 512, 4)
    assert (settings.max_sequence_length, settings.max_attempts_per_caption) == (256, 1)
    assert execution.transformer_variant == "fp8" and tuple(execution.quantized()) == FP8_4B
    assert execution.effective_settings(settings).batch_size == 8


def test_the_options_name_the_transformer_so_a_child_needs_no_registration() -> None:
    _, execution = render_generation(Config())
    assert pickle.loads(pickle.dumps(execution)).quantized() == execution.quantized()
    identity = execution.pixel_identity(render_generation(Config())[0])
    assert identity["transformer_variant"] == {
        "name": "fp8",
        "repo": FP8_4B[0],
        "revision": FP8_4B[1],
    }


@pytest.mark.parametrize(
    "change, message",
    [
        ({"transformer_repo": ""}, "set together"),
        ({"transformer_revision": ""}, "set together"),
        ({"transformer_file": ""}, "set together"),
        ({"transformer_revision": "abc"}, "40-character"),
        ({"transformer_revision": "A" * 40}, "40-character"),
        ({"transformer_file": "model.bin"}, "safetensors"),
        ({"transformer_variant": "bf16"}, "quantized"),
        ({"transformer_variant": ""}, "names the quantized"),
    ],
)
def test_the_transformer_fields_are_all_or_none_and_checked(change: dict, message: str) -> None:
    settings, execution = render_generation(Config())
    broken = replace(execution, **change)
    with pytest.raises(ValueError, match=message):
        broken.validate(broken.effective_settings(settings))


def test_a_variant_outside_the_table_needs_its_own_file() -> None:
    settings, execution = render_generation(Config())
    named = replace(execution, transformer_variant="fp8-4b")  # any label for an explicit file
    named.validate(named.effective_settings(settings))
    with pytest.raises(ValueError, match="transformer file"):
        GenerationExecutionOptions.from_config(
            GenerationExecutionConfig(transformer_variant="fp8-4b")
        ).validate(settings)


def test_the_generation_section_keeps_the_fields_that_enter_every_image_identity() -> None:
    """``request.image_identity`` hashes every ``GenerationConfig`` field, so a new field there
    would change the image ids of the existing pools; the transformer fields are in the options."""
    # the identity hash sorts the keys, so the field order is free; the set is what matters
    names = tuple(asdict(GenerationConfig()))
    assert names == (
        "backend",
        "model_id",
        "model_revision",
        "scheduler",
        "width",
        "height",
        "num_inference_steps",
        "guidance_scale",
        "base_seed",
        "device",
        "dtype",
        "batch_size",
        "max_sequence_length",
        "variant",
        "max_attempts_per_caption",
    )
    # and the 4B recipe has exactly these fields: its identity is the COCO renders' (test below)
    assert tuple(asdict(render_generation(Config())[0])) == (*names, "attempt_policy")


# ---- the isolated call -----------------------------------------------------------------------


def test_an_error_of_the_child_is_raised_in_the_parent(tmp_path) -> None:
    with pytest.raises(TypeError):
        _run_isolated([], tmp_path, {})  # generate_images needs its settings: the child fails


def test_a_child_ends_when_its_parent_is_killed(tmp_path) -> None:
    """A killed parent must not leave a generation process writing into the ledger."""
    script = tmp_path / "parent.py"
    marker = tmp_path / "child.pid"
    script.write_text(
        textwrap.dedent(
            f"""
            import multiprocessing, os, time

            def child(path):
                from caption_curation.render.draw import _die_with_parent
                _die_with_parent()
                open(path, "w").write(str(os.getpid()))
                time.sleep(120)

            if __name__ == "__main__":
                context = multiprocessing.get_context("spawn")
                process = context.Process(target=child, args=({str(marker)!r},))
                process.start()
                time.sleep(120)
            """
        )
    )
    parent = subprocess.Popen(
        [sys.executable, str(script)], env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")}
    )
    try:
        for _ in range(200):
            if marker.is_file() and marker.read_text():
                break
            time.sleep(0.1)
        pid = int(marker.read_text())
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait()
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(pid, signal.SIGKILL)
        pytest.fail("the child outlived its killed parent")
    finally:
        if parent.poll() is None:
            parent.kill()
