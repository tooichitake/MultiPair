"""Typed experiment configuration loaded from TOML.

The defaults below are the settings of the method (SD pool plus FLUX.2-klein-4B renders of a
selected share of the captions); ``[pcmnet]`` and ``[viecap]`` hold the recipes of the two
captioners (``[training] captioner`` names the one a profile trains). A source
profile (``configs/coco.toml``) overrides only what differs for its source, and may name a
parent profile with ``extends`` (a cycle is an error). Tables are merged recursively (the child
wins), every table maps onto a dataclass, unknown keys are an error, and the resolved configuration
is written next to every run.
"""

from __future__ import annotations

from .captioner import CaptionerRecipe
from .curation import (
    SelectionConfig,
)
from .loading import CATALOG, load_catalog, load_config, profile_files
from .pcmnet import PcmnetConfig
from .render import (
    FLUX_4B,
    RENDERERS,
    SD_14,
    GenerationConfig,
    GenerationExecutionConfig,
    RedrawConfig,
    RenderConfig,
    render_execution_default,
)
from .run import (
    PRECISIONS,
    AuditConfig,
    Config,
    EngineConfig,
    EvaluationConfig,
    TrainingConfig,
    to_dict,
)
from .source import (
    ExperimentConfig,
    ModelsConfig,
    SourceConfig,
    SyncConfig,
)
from .viecap import RetrievalEntry, ViecapConfig, ViecapModelConfig

__all__ = [
    "CATALOG",
    "FLUX_4B",
    "PRECISIONS",
    "RENDERERS",
    "SD_14",
    "AuditConfig",
    "CaptionerRecipe",
    "Config",
    "EngineConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "GenerationConfig",
    "GenerationExecutionConfig",
    "ModelsConfig",
    "PcmnetConfig",
    "RedrawConfig",
    "RenderConfig",
    "RetrievalEntry",
    "SelectionConfig",
    "SourceConfig",
    "SyncConfig",
    "TrainingConfig",
    "ViecapConfig",
    "ViecapModelConfig",
    "load_catalog",
    "load_config",
    "profile_files",
    "render_execution_default",
    "to_dict",
]
