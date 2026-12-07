"""Profile values the plan names: arms, titles, styles and the shared test-profile builders."""

from __future__ import annotations

import dataclasses

from caption_curation.config import Config, load_config
from fakes.paths import CONFIGS


def coco() -> Config:
    return load_config(CONFIGS / "coco.toml")


def changed(config: Config, section: str, **fields: object) -> Config:
    """``config`` with the given fields of one section replaced."""
    return dataclasses.replace(
        config, **{section: dataclasses.replace(getattr(config, section), **fields)}
    )


BASELINES = ("pcmnet", "sync", "flow")


# # The arms of the registry, in the order they are run: the main arm,
# then the arms that change one component of it.
RENDER_ARMS = (
    "repair",
    "repair_no_render",
    "repair_argmax",
    "repair_no_reuse",
    "repair_random",
    "repair_all",
    "repair_sd14",
    "repair_related1",
    "repair_related2",
    "repair_one_image",
)
# The control arms of the sampling question: the profile ``coco-controls.toml`` trains them under a
# protocol record of its own, so the study of the main record has every other trained arm.
CONTROL_ARMS = ("repair_related1", "repair_related2", "repair_one_image")


# One setting of every section of ``Config`` whose change changes what a run computes (or, for the
# audit, what it rates): the scope and protocol tests are parametrized over it, so that a section
# with a wrong label (shared, recorded) fails them.
RESULT_CHANGES: dict[str, dict[str, object]] = {
    "experiment": {"device": "cpu"},
    "source": {"pool": "generated"},
    "models": {"siglip_revision": "other-revision"},
    "sync": {"keep_ratio": 0.8},
    "sd_pool": {"guidance_scale": 5.0},
    "sd_pool_execution": {"denoiser_runtime": "torch"},
    "render": {"num_inference_steps": 8},
    "render_execution": {"transformer_variant": "bf16"},
    "redraw": {"base_seed": 7},
    "selection": {"poor_match_share": 0.1},
    "training": {"windows": 4},
    "evaluation": {"extended_metrics": False},
    "pcmnet": {"batch_size": 64},
    "viecap": {"batch_size": 40},
    "audit": {"sample_pairs": 100},
}

# Another value of every host key (``config.scopes.HOST_KEYS``): where something lives or how fast
# it runs, never what is computed. Changing one changes no identity and no record check.
HOST_CHANGES: dict[tuple[str, str], object] = {
    ("experiment", "memory_cgroup"): "/elsewhere",
    ("experiment", "min_disk_free_bytes"): 5_000_000_000,
    ("experiment", "windows_backing_mount"): "/mnt/d",
    ("experiment", "watchdog_min_available_bytes"): 1 << 30,
    ("models", "num_workers"): 0,
    ("models", "cache_directory"): "elsewhere/huggingface",
    ("models", "feature_cache_directory"): "elsewhere/features",
    ("selection", "chunk_rows"): 10_000,
    ("render", "bank_directory"): "elsewhere/{source}_flux4b",
    ("render", "chunk_size"): 500,
    ("redraw", "bank_directory"): "elsewhere/{source}_sd14redraw",
    ("render_execution", "tensorrt_engine_directory"): "elsewhere/engines",
    ("sd_pool_execution", "tensorrt_engine_directory"): "elsewhere/engines",
    ("render_execution", "torch_threads"): 2,
    ("sd_pool_execution", "torch_threads"): 2,
    ("render_execution", "writer_overlap"): False,
    ("sd_pool_execution", "writer_overlap"): True,
    ("training", "concurrent_fits"): 2,
    ("viecap", "vocabulary_directory"): "elsewhere/vocabulary",
}
