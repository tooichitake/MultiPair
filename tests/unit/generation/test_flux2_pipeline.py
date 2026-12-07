"""Block compilation of the FLUX.2 klein pipeline helpers (CPU, no model)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from caption_curation.generation import flux2_pipeline


def test_compile_blocks_compiles_every_block() -> None:
    compiled = []
    block = SimpleNamespace(compile=lambda mode, dynamic: compiled.append((mode, dynamic)))
    transformer = SimpleNamespace(
        transformer_blocks=[block] * 2, single_transformer_blocks=[block] * 3
    )
    flux2_pipeline.compile_blocks(transformer, "default")
    assert compiled == [("default", False)] * 5


def test_runner_arguments_match_the_real_kv_pipeline_signature() -> None:
    import inspect

    from diffusers import Flux2KleinKVPipeline

    from caption_curation.generation.runner import pipeline_arguments
    from fakes.generation import flux_settings, sd14_initial_settings

    accepted = set(inspect.signature(Flux2KleinKVPipeline.__call__).parameters)
    flux = pipeline_arguments(flux_settings())
    assert set(flux) | {"prompt", "generator"} <= accepted
    assert "guidance_scale" not in flux and flux["max_sequence_length"] == 256
    assert pipeline_arguments(sd14_initial_settings())["guidance_scale"] == 7.5


def test_the_templated_prompt_length_uses_flux_s_own_tokenizer() -> None:
    from transformers import AutoTokenizer

    from caption_curation.generation.request import templated_prompt_length
    from fakes.generation import FLUX_ID, FLUX_REVISION, flux_settings
    from fakes.paths import REPOSITORY

    snapshot = (
        REPOSITORY
        / "models/huggingface"
        / ("models--" + FLUX_ID.replace("/", "--"))
        / "snapshots"
        / FLUX_REVISION
        / "tokenizer"
    )
    if not snapshot.is_dir():
        pytest.skip("the FLUX.2 klein tokenizer is not downloaded on this machine")
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    prompt = "Change the dog on the left sofa to a black dog. Keep the sofa unchanged."
    assert templated_prompt_length(tokenizer, prompt, flux_settings()) == {
        "prompt_template_tokens": 29,  # 16 words plus the template
        "prompt_truncated": False,
    }
