"""Recipes, settings validation and execution options (no model, no GPU)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from caption_curation.config import (
    Config,
    GenerationConfig,
    render_execution_default,
)
from caption_curation.generation.backends import metadata_json_values
from caption_curation.generation.recipes import (
    GenerationExecutionOptions,
    GenerationSettings,
)
from fakes.generation import (
    FP8_4B,
    flux_settings,
    plain_execution,
    sd14_initial_settings,
)


def test_initial_pool_settings_from_config() -> None:
    config = Config().sd_pool
    settings = GenerationSettings.from_config(config, attempt_policy="initial")
    assert settings.backend == "sd14" and settings.variant == "" and settings.dtype == "float16"
    assert settings.num_inference_steps == 20 and settings.guidance_scale == 7.5
    assert settings.max_attempts_per_caption == 3
    with pytest.raises(ValueError, match="attempt policies"):
        GenerationSettings.from_config(config)  # SD1.4 builds initial pools only


def test_flux_has_no_initial_policy() -> None:
    with pytest.raises(ValueError, match="attempt policies"):
        GenerationSettings.from_config(GenerationConfig(), attempt_policy="initial")


@pytest.mark.parametrize(
    "change",
    [
        {"device": "cpu"},
        {"variant": "fp16"},
        {"max_sequence_length": 0},
        {"dtype": "float64"},
        {"guidance_scale": math.inf},
        {"width": 60},
        {"batch_size": 0},
        {"base_seed": -1},
        {"model_revision": ""},
    ],
)
def test_invalid_settings_are_refused(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(flux_settings(), **change).validate()


def test_execution_defaults_are_the_flux_stack() -> None:
    options = GenerationExecutionOptions.from_config(render_execution_default())
    assert options.transformer_variant == "fp8" and options.trim_text_encoder
    assert options.compile_denoiser and options.compile_vae and options.writer_overlap
    assert options.effective_settings(flux_settings()).batch_size == 8
    assert plain_execution().effective_settings(flux_settings()).batch_size == 2
    options.validate(flux_settings())
    pool = GenerationExecutionOptions.from_config(Config().sd_pool_execution)
    assert pool.denoiser_runtime == "tensorrt" and not pool.compile_denoiser
    pool.validate(sd14_initial_settings())


@pytest.mark.parametrize(
    "options, settings",
    [
        (plain_execution(denoiser_runtime="tensorrt"), flux_settings()),
        (plain_execution(trim_text_encoder=True), sd14_initial_settings()),
        (plain_execution(transformer_variant="fp8"), sd14_initial_settings()),
        (plain_execution(transformer_variant="int4"), flux_settings()),
        (plain_execution(compile_denoiser=True), sd14_initial_settings()),
        (
            plain_execution(writer_overlap=True),
            flux_settings(width=2048, height=2048, batch_size=8),
        ),
    ],
)
def test_invalid_execution_options_are_refused(options, settings) -> None:
    with pytest.raises(ValueError):
        options.validate(settings)


def test_pixel_identity_covers_options_that_change_pixels() -> None:
    settings = flux_settings()
    assert plain_execution(writer_overlap=True).pixel_identity(settings) is None
    identity = plain_execution(
        compile_denoiser=True, compile_vae=True, transformer_variant="fp8"
    ).pixel_identity(settings)
    assert identity["backend"] == "torch.compile" and identity["target"] == "transformer blocks"
    assert identity["mode"] == "default"
    assert identity["compile_vae"] == {"target": "vae.decoder", "dynamic": False}
    assert identity["transformer_variant"]["revision"] == FP8_4B[1]
    assert identity["transformer_variant"]["repo"] == FP8_4B[0]
    assert isinstance(identity["torch_version"], str)
    pool = plain_execution(denoiser_runtime="tensorrt").pixel_identity(sd14_initial_settings())
    assert pool is not None and pool["target"] == "unet" and pool["backend"] == "torch-tensorrt"


def test_metadata_values_tag_nonfinite_floats() -> None:
    value = {"clip": math.inf, "low": -math.inf, "x": [1.5, math.nan], "name": "Euler"}
    assert metadata_json_values(value) == {
        "clip": {"nonfinite_float": "+inf"},
        "low": {"nonfinite_float": "-inf"},
        "x": [1.5, {"nonfinite_float": "nan"}],
        "name": "Euler",
    }


def test_only_the_sd14_pools_run_without_the_safety_checker() -> None:
    from caption_curation.config import Config

    config = Config()
    assert config.sd_pool_execution.safety_checker is False
    assert config.render_execution.safety_checker is True
