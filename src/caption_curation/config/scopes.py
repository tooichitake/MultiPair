"""Which part of the configuration a hash covers.

Every section of ``Config`` has a scope. The two captioners of a source share the products of
stages 01-04, so the receipt of such a stage must change only when something that can change its
products changes: it carries ``Config.shared_identity``, the hash of the sections of scope
``SHARED``. Every other receipt carries ``Config.identity``, the hash of the whole configuration
but for the recipe of the captioner the profile does not train. The sections of scope ``RECIPE``
(``RECIPE_SECTIONS``) are the one list of the captioners: ``registry`` names each captioner after
its section.
Neither hash covers the host keys (``HOST_KEYS``: where something lives and how fast it runs), and
neither does the protocol record, so moving a cache or a bank, or changing
``configs/machine.toml``, changes no identity and invalidates no record.

Both hashes only warn (hash policy). A stage entered again with ``--resume`` compares its identity
with the receipt of the previous attempt (``RunContext._open_logs``), and a stage that reads a
producer compares the producer's receipt with the identity this profile would write for that stage
(``RunContext.require``, kind ``producer``): the profile of the other captioner of a source warns
when it reads stages 01-04 that were made with other settings. What is hard is the protocol record
(``protocol.CHECKED``).

A section added to ``Config`` without a scope fails ``tests/unit/config/test_config_scopes.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

# The section can change the products of stages 01-04 (the prepared tables and benchmarks, the
# features, the selection and the pairs), and with them everything after.
SHARED = "shared"
# The section shapes the fits and their decodes of every captioner (stages 05 and 06).
CAPTIONER = "captioner"
# The section is the recipe of one captioner, named like it: the profile reads the one it trains.
RECIPE = "recipe"
# The section changes neither: the audit rates pairs after the fact.
NEITHER = "neither"

SECTION_SCOPES: dict[str, str] = {
    "experiment": SHARED,
    "source": SHARED,
    "models": SHARED,
    "sync": SHARED,
    "sd_pool": SHARED,
    "sd_pool_execution": SHARED,
    "render": SHARED,
    "render_execution": SHARED,
    "redraw": SHARED,
    "selection": SHARED,
    "evaluation": SHARED,  # stages 01 and 02 prepare and encode its benchmarks
    "training": CAPTIONER,
    "pcmnet": RECIPE,
    "viecap": RECIPE,
    "audit": NEITHER,
}
SHARED_SECTIONS = tuple(name for name, scope in SECTION_SCOPES.items() if scope == SHARED)
RECIPE_SECTIONS = tuple(name for name, scope in SECTION_SCOPES.items() if scope == RECIPE)

# Host keys: settings that say where something lives or how fast it runs, never what is computed.
# The memory cgroup, the disk margin and the Windows volume behind it, the host-memory watchdog,
# the decoding processes of the encoders and the number of fits trained at once; the directories of
# the model snapshots, the encoder cache, the render and redraw banks and the TensorRT engines
# (what a bank holds carries its own identity); the restart unit of a bank (``chunk_size``) and the
# streamed block of the selector (``chunk_rows``), which bound memory and work lost; the CPU
# threads and the writer overlap of the generators; the location of the ViECap vocabularies (their
# content enters the bank identity by SHA-256). ``configs/machine.toml`` sets some of them. They
# are left out of every identity and of the protocol record's sections. What changes a picture or a
# fit stays in: the batch sizes of the recipes and of the decode, the compile and runtime options
# of the generators, the fitted features' ``kmeans_batch_size`` and ``quantile_subsample``.
HOST_KEYS: tuple[tuple[str, str], ...] = (
    ("experiment", "memory_cgroup"),
    ("experiment", "min_disk_free_bytes"),
    ("experiment", "windows_backing_mount"),
    ("experiment", "watchdog_min_available_bytes"),
    ("models", "num_workers"),
    ("models", "cache_directory"),
    ("models", "feature_cache_directory"),
    ("selection", "chunk_rows"),
    ("render", "bank_directory"),
    ("render", "chunk_size"),
    ("redraw", "bank_directory"),
    ("render_execution", "tensorrt_engine_directory"),
    ("sd_pool_execution", "tensorrt_engine_directory"),
    ("render_execution", "torch_threads"),
    ("sd_pool_execution", "torch_threads"),
    ("render_execution", "writer_overlap"),
    ("sd_pool_execution", "writer_overlap"),
    ("training", "concurrent_fits"),
    ("viecap", "vocabulary_directory"),
)
# Keys of a shared section that still cannot change the products of stages 01-04: a smoke profile
# runs the same stages 01-04 as the formal profile of its source, a run or a study name only names
# the tree, the protocol path names the record, and ``seed`` feeds the descriptive tie analysis of
# stage 02 alone.
NOT_SHARED_KEYS: tuple[tuple[str, str], ...] = (
    ("experiment", "smoke"),
    ("experiment", "run"),
    ("experiment", "study_id"),
    ("experiment", "protocol"),
    ("experiment", "seed"),
)


def identity_sections(resolved: Mapping[str, Any]) -> list[str]:
    """The sections of ``Config.identity``: every section but the recipes of the captioners the
    profile does not train (``[training] captioner`` names the one it does), so that a recipe the
    profile never reads moves none of its identities."""
    trained = resolved["training"]["captioner"]
    return [name for name in resolved if name not in RECIPE_SECTIONS or name == trained]


def section_view(
    resolved: Mapping[str, Any],
    sections: Iterable[str],
    *,
    left_out: Iterable[tuple[str, str]] = (),
) -> dict[str, dict[str, Any]]:
    """The named sections of a resolved configuration (``to_dict``) without the host keys and
    without ``left_out`` (pairs of section and key)."""
    excluded = {*HOST_KEYS, *left_out}
    return {
        name: {key: value for key, value in resolved[name].items() if (name, key) not in excluded}
        for name in sections
    }
