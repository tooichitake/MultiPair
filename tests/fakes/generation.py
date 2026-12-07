"""CPU fakes for the generation runner (no CUDA, no model)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from caption_curation.config import Config, GenerationExecutionConfig, render_execution_default
from caption_curation.generation import runner
from caption_curation.generation.recipes import GenerationExecutionOptions, GenerationSettings

FLUX_ID = "black-forest-labs/FLUX.2-klein-4B"
FLUX_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
_FP8 = render_execution_default()
FP8_4B = (_FP8.transformer_repo, _FP8.transformer_revision, _FP8.transformer_file)


def fake_image(seed: int, width: int, height: int) -> Image.Image:
    """Pixels determined by the seed alone (so a resumed or repeated draw is byte-identical)."""
    rng = np.random.default_rng(seed % 2**32)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


@dataclass
class FakeOutput:
    images: list
    nsfw_content_detected: list | None = None


@dataclass
class FakePipeline:
    """Stand-in for a diffusers pipeline call; ``generator`` receives the plain seeds."""

    flagged: Callable[[str, int], bool] | None = None  # (prompt, seed) -> safety flag
    failures: dict[int, BaseException] = field(default_factory=dict)  # call index -> error
    delay: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(
        self,
        *,
        prompt: Sequence[str],
        generator: Sequence[int],
        height: int,
        width: int,
        **arguments: Any,
    ) -> FakeOutput:
        index = len(self.calls)
        self.calls.append(
            {
                "prompt": list(prompt),
                "seeds": list(generator),
                **arguments,
            }
        )
        if self.delay:
            import time

            time.sleep(self.delay)
        if index in self.failures:
            raise self.failures[index]
        images = [fake_image(seed, width, height) for seed in generator]
        flags = None
        if self.flagged is not None:
            flags = [self.flagged(text, seed) for text, seed in zip(prompt, generator, strict=True)]
        return FakeOutput(images, flags)


def factory_for(pipe: Any, snapshot: Path) -> Callable[..., tuple[Any, Path]]:
    loads = []

    def factory(
        settings: GenerationSettings,
        cache_dir: str,
        *,
        execution: GenerationExecutionOptions,
    ) -> tuple[Any, Path]:
        loads.append(settings)
        return pipe, snapshot

    factory.loads = loads  # type: ignore[attr-defined]
    return factory


def refusing_factory(*_: Any, **__: Any) -> tuple[Any, Path]:
    raise AssertionError("The pipeline must not be loaded")


def flux_settings(**changes: Any) -> GenerationSettings:
    """The configured FLUX recipe at 64 x 64 with batches of two."""
    settings = GenerationSettings.from_config(Config().render.generation_config())
    return replace(settings, **{"width": 64, "height": 64, "batch_size": 2, **changes})


def sd14_initial_settings(**changes: Any) -> GenerationSettings:
    """The configured SD1.4 pool recipe at 64 x 64 with batches of two."""
    settings = GenerationSettings.from_config(Config().sd_pool, attempt_policy="initial")
    return replace(settings, **{"width": 64, "height": 64, "batch_size": 2, **changes})


def plain_execution(**changes: Any) -> GenerationExecutionOptions:
    """Eager BF16 execution (no compile, no trim, no FP8) with ``changes`` applied."""
    plain = {
        "writer_overlap": False,
        "compile_denoiser": False,
        "compile_vae": False,
        "trim_text_encoder": False,
        "transformer_variant": "bf16",
        "batch_size": None,
    }
    values = {**plain, **changes}
    if values["transformer_variant"] == "fp8":  # the official 4B file, named by the options
        values.setdefault("transformer_repo", FP8_4B[0])
        values.setdefault("transformer_revision", FP8_4B[1])
        values.setdefault("transformer_file", FP8_4B[2])
    config = GenerationExecutionConfig(**values)
    return GenerationExecutionOptions.from_config(config)


def use_seed_only_generators(monkeypatch: pytest.MonkeyPatch) -> None:
    """No CUDA generator on CPU: the fake pipeline receives the integer seeds instead."""
    monkeypatch.setattr(runner, "_seeded_generators", lambda seeds, device: list(seeds))
