"""The cache key of the SD1.4 TensorRT engine (no GPU): any change of the environment or the shapes
gives another key, so an engine built elsewhere is never loaded."""

from __future__ import annotations

from dataclasses import replace

import pytest

from caption_curation.generation.tensorrt import engine_key
from fakes.generation import plain_execution, sd14_initial_settings

VERSIONS = {"torch": "2.14.0+cu132", "cuda": "13.2", "torch_tensorrt": "2.14.0", "tensorrt": "11.1"}


def key(**changes) -> str:
    arguments = {
        "settings": sd14_initial_settings(),
        "execution": plain_execution(denoiser_runtime="tensorrt"),
        "rows": 32,
        "latent": (64, 64),
        "versions": VERSIONS,
        "gpu": "NVIDIA GeForce RTX 5090 sm_120",
    }
    return engine_key(**{**arguments, **changes})


def test_key_is_stable() -> None:
    assert key() == key() and len(key()) == 24


@pytest.mark.parametrize(
    "changes",
    [
        {"rows": 16},
        {"latent": (96, 96)},
        {"gpu": "NVIDIA GeForce RTX 4090 sm_89"},
        {"versions": {**VERSIONS, "torch": "2.13.0+cu130"}},
        {"versions": {**VERSIONS, "cuda": "13.0"}},
        {"versions": {**VERSIONS, "torch_tensorrt": "2.13.0"}},
        {"versions": {**VERSIONS, "tensorrt": "11.0.0.114"}},
        {"settings": replace(sd14_initial_settings(), model_revision="other")},
        {"execution": plain_execution(denoiser_runtime="tensorrt", tensorrt_workspace_gib=8)},
    ],
)
def test_key_changes_with_what_decides_the_engine(changes: dict) -> None:
    assert key(**changes) != key()
