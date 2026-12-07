"""The SD1.4 redraw: its generation settings, seed stream and bank are not the FLUX renders'."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pytest

from caption_curation.config import FLUX_4B, RENDERERS, SD_14, Config
from caption_curation.generation.request import image_identity
from caption_curation.render.draw import render_generation, render_request, render_seed


def test_the_flux_renderer_is_the_default_and_unchanged() -> None:
    settings, execution = render_generation(Config())
    assert (settings, execution) == render_generation(Config(), FLUX_4B)


def test_the_redraw_uses_the_sd14_pool_recipe_with_one_attempt_and_its_own_seed_stream() -> None:
    config = Config()
    settings, execution = render_generation(config, SD_14)
    pool = config.sd_pool
    assert settings.backend == "sd14" and settings.model_id == pool.model_id
    assert settings.model_revision == pool.model_revision
    assert (settings.num_inference_steps, settings.guidance_scale) == (20, 7.5)
    assert settings.attempt_policy == "initial" and settings.max_attempts_per_caption == 1
    assert settings.base_seed == config.redraw.base_seed != pool.base_seed
    assert execution.denoiser_runtime == "tensorrt" and execution.transformer_variant == "bf16"


def test_a_redraw_is_never_the_pool_picture_or_the_flux_render_of_the_same_caption() -> None:
    config = Config()
    pool = replace(config.sd_pool, base_seed=config.sd_pool.base_seed)
    from caption_curation.generation.recipes import GenerationSettings

    pool_settings = GenerationSettings.from_config(pool, attempt_policy="initial")
    redraw, _ = render_generation(config, SD_14)
    flux, _ = render_generation(config, FLUX_4B)
    args = ("caption:1", "a man rides a horse")
    seeds = {
        "pool": render_seed(pool_settings, *args),
        "redraw": render_seed(redraw, *args),
        "flux": render_seed(flux, *args),
    }
    assert len(set(seeds.values())) == 3
    # with the pool's own stream the redraw would repeat the pool's seed: that is what [redraw]
    # base_seed prevents
    same_stream = replace(redraw, base_seed=pool.base_seed)
    assert render_seed(same_stream, *args) == seeds["pool"]
    # the image identity differs too: the same request is another image under another recipe
    request = render_request(1, *args)
    identities = {
        name: image_identity(request, settings, attempt_index=0, pixel_execution=None)[0]
        for name, settings in (("redraw", redraw), ("flux", flux), ("pool", pool_settings))
    }
    assert len(set(identities.values())) == 3


def test_an_unknown_renderer_is_refused_and_the_renderers_are_two() -> None:
    assert RENDERERS == ("flux4b", "sd14")
    with pytest.raises(ValueError, match="Unknown renderer"):
        render_generation(Config(), "dalle")


def test_the_redraw_bank_is_a_directory_of_its_own_per_source() -> None:
    config = Config()
    assert config.render_bank_path("/p", FLUX_4B) != config.render_bank_path("/p", SD_14)
    assert Path(config.render_bank_path("/p", SD_14)).name == "synthimgcap_coco_sd14redraw"
    other = replace(config, source=replace(config.source, name="flickr30k"))
    assert other.render_bank_path("/p", SD_14).name == "synthimgcap_flickr30k_sd14redraw"
    assert asdict(config.redraw)["base_seed"] == 20_261_106
