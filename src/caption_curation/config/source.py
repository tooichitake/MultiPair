"""The sections of the experiment itself: run identity, source, models and the SynC front end."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    # The study the run trees belong to: the first level of ``runs/<study_id>/`` and the id the
    # protocol record carries.
    study_id: str = "paper-l6-r22"
    # The name of the run tree ``runs/<study_id>/<run>/`` apart from the data source: empty is the
    # source's name. Profiles of one source that share stages 01-04 (the two captioners) leave it
    # empty; a smoke profile names its own tree, so that it never writes into the formal one.
    run: str = ""
    # Free space kept on the project disk and, on WSL, on the Windows volume backing it: a margin of
    # 10 GB so that the Windows host does not run out of space under WSL (the user lifted the
    # earlier 50 GB floor).
    min_disk_free_bytes: int = 10_000_000_000
    windows_backing_mount: str = "auto"  # "auto" (detect on WSL), a mount such as "/mnt/c", or ""
    # cgroup v2 path heavy stages join (e.g. "/ccjob" on the WSL machine); "" runs without one.
    memory_cgroup: str = ""
    # The device every model of the run computes on: the encoders, the SynC front end, the fits and
    # their decodes. The image generators have their own (``[render] device``, ``[sd_pool]
    # device``: they enter the identity of the banks they fill).
    device: str = "cuda"
    seed: int = 1234  # descriptive sampling (sanity probes, tie analysis); not a method setting
    # A smoke profile runs the stages that train on a tiny budget (a short fit that is not a
    # result); it needs no protocol record.
    smoke: bool = False
    # The protocol record a formal profile trains under (``protocol.require_protocol``): stage 05
    # refuses a profile, an arm or a setting the record does not list. Written by
    # ``tools/write_protocol.py`` and committed before the run.
    protocol: str = "protocols/r22-protocol.json"
    # The host-memory watchdog stops a stage when the host's available memory falls below this
    # many bytes.
    watchdog_min_available_bytes: int = int(2.5 * 1024**3)

    def __post_init__(self) -> None:
        if self.run in (".", "..") or "/" in self.run or "\\" in self.run:
            raise ValueError(f"[experiment] run is the name of one directory, got {self.run!r}")


@dataclass(frozen=True)
class SourceConfig:
    # The training source: it names the run tree (unless ``[experiment] run`` is set), the render
    # and redraw banks (``synthimgcap_<name>_...``) and, for a generated pool, the entry of the
    # catalog's ``[extensions]``.
    name: str = "coco"
    pool: str = "released"  # released (SynthImgCap pixels) | generated (SD1.4 pool)


@dataclass(frozen=True)
class ModelsConfig:
    # The Hugging Face cache of the pinned model snapshots (from the project root).
    cache_directory: str = "models/huggingface"
    # Where the encoders cache their outputs, keyed by model and input (from the project root).
    feature_cache_directory: str = "data/interim/features"
    # The retrieval encoder of the SynC front end (SigLIP2).
    siglip_id: str = "timm/ViT-B-16-SigLIP2-256"
    # Pinned commit of the SigLIP2 snapshot.
    siglip_revision: str = "fb14461786ff5cd7b18210817522546f28c7143a"
    # The image encoder of the captioners (CLIP ViT-B/32).
    clip_id: str = "openai/clip-vit-base-patch32"
    # Pinned commit of the CLIP snapshot.
    clip_revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    # The sentence encoder of SynC's round-trip score (MiniLM).
    sbert_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Pinned commit of the MiniLM snapshot.
    sbert_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    num_workers: int = 4  # image-decoding workers of the encoders


@dataclass(frozen=True)
class SyncConfig:
    """SynC front end, unchanged from the SynC paper: Top-50 retrieval, Top-15 forward candidates,
    Top-2 reverse references, maximum FP16 MiniLM round-trip score; SynC keeps the top 90%."""

    # Candidate pictures kept per caption (the forward Top-k of the Top-50 retrieval).
    forward_k: int = 15
    # Reference captions per candidate picture that the round-trip score compares with.
    reverse_k: int = 2
    # The share of the captions SynC keeps (those with the best round-trip scores).
    keep_ratio: float = 0.9
    # Precision of the round-trip dot products.
    score_dtype: str = "float16"
    # Rows whose 50th and 51st retrieval scores are this close are recomputed with the exact
    # one-query oracle, which keeps the upstream tie order.
    boundary_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 < self.keep_ratio <= 1.0:
            raise ValueError(f"[sync] keep_ratio must lie in (0, 1], got {self.keep_ratio}")
        if self.forward_k < 1 or self.reverse_k < 1:
            raise ValueError("[sync] forward_k and reverse_k must be at least 1")
