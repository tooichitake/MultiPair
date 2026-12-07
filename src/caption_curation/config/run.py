"""The sections of the run: what the fits of every captioner share, evaluation, the audit and
the whole ``Config``."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils.io import hash_json
from .captioner import CaptionerRecipe
from .curation import SelectionConfig
from .pcmnet import PcmnetConfig
from .render import (
    FLUX_4B,
    RENDERERS,
    GenerationConfig,
    GenerationExecutionConfig,
    RedrawConfig,
    RenderConfig,
    render_execution_default,
)
from .scopes import NOT_SHARED_KEYS, SHARED_SECTIONS, identity_sections, section_view
from .source import (
    ExperimentConfig,
    ModelsConfig,
    SourceConfig,
    SyncConfig,
)
from .viecap import ViecapConfig


@dataclass(frozen=True)
class EngineConfig:
    """The vLLM engine of the Q-Judger audit (``[audit.engine]``).

    The kernel settings follow the Q-Judger deployment decision: the ``b12x`` NVFP4 linear kernel,
    FlashInfer autotuning of ``fp4_gemm`` skipped, FP8 KV cache.
    """

    # 128 sequences at 0.88 of the GPU, 12,288 tokens, 1,500-row request files. Q-Judger reasons
    # ~2,200 tokens per pair at ~1,185 tokens/s (~1.9 s per row, ~47 min per file).
    max_num_seqs: int = 128
    gpu_memory_utilization: float = 0.88  # share of the GPU memory vLLM may use
    max_model_len: int = 12288  # context length: prompt, reasoning and answer together
    linear_backend: str = "b12x"  # vLLM's NVFP4 linear kernel
    kv_cache_dtype: str = "fp8"  # dtype of the attention KV cache
    dtype: str = "bfloat16"  # dtype of the activations and the unquantized weights
    autotune_skip_ops: tuple[str, ...] = ("fp4_gemm",)  # ops FlashInfer does not autotune
    enable_prefix_caching: bool = False  # vLLM's prefix cache of repeated prompt starts
    cudagraph_sizes: tuple[int, ...] = ()  # () derives 1, 2, 4, 8, 16, ... max_num_seqs
    max_num_batched_tokens: int = 0  # 0 keeps the vLLM default
    # Host memory of vLLM's multimodal processor cache (GiB). None keeps the vLLM default of 4 GiB,
    # which vLLM allocates once in the client process and once in the engine core (up to 8 GiB of
    # host memory); the audit judges every (caption, picture) pair once, so the cache saves almost
    # nothing. 0 switches it off. The cache only skips re-processing an image it has seen: the
    # ratings do not depend on it.
    mm_processor_cache_gb: float | None = None
    v1_multiprocessing: bool = True  # run the V1 engine core in a process of its own
    # vLLM reasoning parser of the model ("qwen3"): needed for a per-request thinking budget and for
    # structured outputs that start only after the reasoning (judge options thinking_token_budget
    # and constrained_json): the budget and the answer schema need it; "" leaves both off.
    reasoning_parser: str = "qwen3"
    # Data type of the linear-attention (GDN) recurrent state of the hybrid Q-Judger model, a
    # vLLM ``mamba_ssm_cache_dtype``: "auto" keeps the model's own FP32 state. The state, not the
    # attention KV cache, limits how many sequences run at once (about 150 MB of the 250 MB each
    # sequence holds), so "bfloat16" fits about 1.5 times as many sequences into the same memory
    # (an efficiency measurement). It changes the numerics of the judge slightly, which
    # is why it is opt-in.
    mamba_ssm_cache_dtype: str = "auto"
    batch_rows: int = 1500  # rows per request file sent to the worker (one committed shard)
    request_timeout_seconds: float = 86400.0  # upper bound for one request file
    load_timeout_seconds: float = 3600.0  # model load, CUDA graph capture and warm-up
    # A request file without an answer after max(min_stall_seconds, rows * stall_seconds_per_row)
    # counts as a hang: the worker is replaced and the file sent again (hang_retries times). A
    # file counts as hung only after 6 s per row: a working audit was once cut off at 900 s.
    stall_seconds_per_row: float = 6.0
    min_stall_seconds: float = 900.0  # a request file is never called hung before this
    hang_retries: int = 1  # resends of a hung request file before the stage stops


MAX_CONCURRENT_FITS = 3
PRECISIONS = ("fp32", "bf16")  # "fp32": the eager reference; "bf16": autocast (CUDA only)

# The directory of the run trees, under the project root: ``runs/<study_id>/<run>/``.
RUNS_DIRECTORY = "runs"


@dataclass(frozen=True)
class TrainingConfig:
    """How the fits of a profile are trained, whatever the captioner. The captioner's own recipe
    (batch size, warm-up, Adam, beam search, its network) is its section, ``[pcmnet]`` or
    ``[viecap]``. Every method of a source trains the same number of optimizer steps:
    windows * floor(retained pairs of ``registry.BUDGET_REFERENCE`` / batch_size of the
    captioner), with every benchmark of ``[evaluation] benchmarks`` decoded per window."""

    # The arms the profile trains (registered arms, ``registry.METHODS``), in the order of the runs.
    methods: tuple[str, ...] = ("sync",)
    # Three seeds; the reading is their mean.
    seeds: tuple[int, ...] = (1234, 1235, 1236)
    # Windows of one fit, the same for every arm, baselines included. The learning-rate schedule
    # depends on the step only, so the schedule of the first windows does not change with their
    # number.
    windows: int = 16
    # Arithmetic of the training step, one for every fit of a study, baselines included, and with
    # it the execution path. "bf16" is official-style autocast
    # (torch.autocast around the model forward and the loss, backward outside it, FP32 parameters,
    # gradients and optimizer state, no gradient scaler) with torch.compile in mode
    # "reduce-overhead" (Inductor's CUDA graphs), fused Adam and the batches prefetched to the
    # device; CUDA only. "fp32" is the eager reference on any device (strict FP32, plain Adam).
    # The ViECap fit reads only the autocast part of it. A fit continues only with the precision
    # it started with. Decoding and scoring stay strict FP32.
    precision: str = "bf16"
    # Fits of the configured seeds trained at the same time (child processes). 1 trains them one
    # after the other. At most 3 (an arm has three seeds; more fit processes do not fit the memory
    # cgroup of this host). An arm with fewer seeds than ``concurrent_fits`` runs them all at once
    # (the stage takes the smaller).
    concurrent_fits: int = 1
    # Which captioner the fits of the profile train (stage 05 decodes every benchmark in every
    # window; stage 06 reads the stored predictions): the name of a registered captioner
    # (``registry.CAPTIONERS``) and of the ``Config`` section that holds its recipe
    # (``Config.captioner_recipe``). The arms are the same registry arms: the captioner is a
    # property of the profile, not of the arm.
    captioner: str = "pcmnet"

    def __post_init__(self) -> None:
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(seed < 0 for seed in self.seeds)
        ):
            raise ValueError("[training] seeds must be distinct nonnegative integers")
        if self.concurrent_fits < 1:
            raise ValueError(
                f"[training] concurrent_fits must be at least 1, got {self.concurrent_fits}"
            )
        if self.concurrent_fits > MAX_CONCURRENT_FITS:
            raise ValueError(
                f"[training] concurrent_fits is at most {MAX_CONCURRENT_FITS}, got "
                f"{self.concurrent_fits}: more fit processes do not fit the memory cgroup and "
                f"the CPUs of this host and gain no speed; set concurrent_fits <= "
                f"{MAX_CONCURRENT_FITS}"
            )
        if self.precision not in PRECISIONS:
            raise ValueError(
                f"[training] precision must be {' or '.join(PRECISIONS)}, got {self.precision}"
            )


@dataclass(frozen=True)
class EvaluationConfig:
    # The caption metrics stage 06 scores at the chosen windows. CIDEr must be among them: it
    # chooses the windows and the stage checks it against the window records.
    metrics: tuple[str, ...] = (
        "Bleu_1",
        "Bleu_2",
        "Bleu_3",
        "Bleu_4",
        "METEOR",
        "ROUGE_L",
        "CIDEr",
        "SPICE",
    )
    # The benchmarks every fit is decoded on (``benchmarks.BENCHMARKS``: coco, flickr30k, nocaps),
    # each on its evaluated split and, for NoCaps, in its in / near / out subsets; the first is the
    # source's own benchmark. Every window of a fit decodes all of them (inference only, no extra
    # training) and the stage that scores an arm reads them all. Each name needs its prepared split
    # (stage 01) and CLIP features (stage 02); a ViECap profile needs a retrieval entry for each.
    # A source with a released pool lists its own name first (checked at load); CC3M and SS1M have
    # no benchmark of their own and read this default, COCO first.
    benchmarks: tuple[str, ...] = ("coco",)
    # Also compute the output-quality metrics beyond the caption metrics (CLIPScore, approximate
    # CHAIR, diversity, gender words, rarity) for every benchmark, not for its subsets.
    extended_metrics: bool = True


@dataclass(frozen=True)
class AuditConfig:
    # The arms the audit rates (Q-Judger) and exports a blind human panel of: one list, because a
    # rated pair and an exported pair are the same pairs (the human panel is a prefix of the rated
    # one). Empty: no audit. The audit is one stage of the source that runs after every listed arm
    # is evaluated and rates the pairs of all of them in one judge session. The order matters: an
    # arm's pairs are also compared with the pairs of the arms listed before it
    # (``compared_with``), so the baselines (the arms stage 02 makes) are listed first: the
    # profile checks it at load.
    arms: tuple[str, ...] = ()
    # The control arm: the audit rates its pair of the same captions next to the arm's pairs, so
    # the alignment cost of the arm's pictures is measured against it (SynC's own pairs). Its pairs
    # come from stage 02; the audit of the control itself has no control block.
    control: str = "sync"
    # An arm's panel (the unit is the (caption, picture) pair): ``sample_pairs`` pairs of the arm,
    # taken as whole captions in the first part of one seeded order of all captions (the same order
    # for every arm, so arms share captions); the ``own`` and ``other`` strata are the role views
    # of the same pairs, and ``render_pairs`` pairs whose picture is a render form the ``render``
    # stratum (drawn in the same order from the captions that have one). The human export takes
    # the ``human_`` counts of the same strata, a prefix of the rated panel.
    sample_pairs: int = 2000
    render_pairs: int = 2000  # the render stratum: pairs whose picture is a render
    human_sample_pairs: int = 400  # the human export of the sample, a prefix of the rated panel
    human_render_pairs: int = 400  # the human export of the render stratum
    seed: int = 4101  # seed of the one order of all captions every panel is cut from

    # User decision (a smoke study of the judge budget and its gold labels): the official
    # 4,096 output tokens (reasoning and answer together), a reasoning budget of 3,700 tokens (vLLM
    # forces the end of the thinking there; the answer needs at most 356 tokens with free
    # whitespace, 396 are left) and the answer constrained to the checklist schema after the
    # reasoning. With the 4,096 cap and no budget 15 of 300 responses (5%) were cut off; the
    # budget lets none be cut (7% of the pairs are ended early). Against the gold labels no
    # setting is detectably different: the AUC of one run moves by 0.04 between two orders of the
    # same requests (0.845, 0.809), more than any setting changes it.
    judge_options: dict = field(
        default_factory=lambda: {
            "max_new_tokens": 4096,
            "thinking_token_budget": 3700,
            "constrained_json": True,
        }
    )
    engine: EngineConfig = field(default_factory=EngineConfig)  # the vLLM engine of the judge

    def compared_with(self, method: str) -> tuple[str, ...]:
        """The arms whose rated pairs the arm's are compared with besides the control's: the arms
        listed before it (their panels are rated in the same session, so a comparison rates
        nothing new), the control left out."""
        earlier = self.arms[: self.arms.index(method)] if method in self.arms else ()
        return tuple(arm for arm in earlier if arm != self.control)


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    # The SD1.4 recipe: the initial pool of the sources that have no released pictures (CC3M,
    # SS1M) and the drawing of the SD1.4 redraw arm.
    sd_pool: GenerationConfig = field(
        default_factory=lambda: GenerationConfig(
            backend="sd14",
            model_id="CompVis/stable-diffusion-v1-4",
            model_revision="133a221b8aa7292a167afc5127cb63fb5005638b",
            # The pinned snapshot's fp32 weights loaded as float16.
            variant="",
            scheduler="DPMSolverMultistepScheduler",
            num_inference_steps=20,
            guidance_scale=7.5,
            dtype="float16",
            batch_size=4,
            max_attempts_per_caption=3,
        )
    )
    # SD1.4 pools: a Torch-TensorRT FP16 UNet engine and a compiled VAE decoder.
    sd_pool_execution: GenerationExecutionConfig = field(
        default_factory=lambda: GenerationExecutionConfig(
            batch_size=16,
            writer_overlap=False,
            compile_denoiser=False,
            compile_vae=True,
            trim_text_encoder=False,
            transformer_variant="bf16",
            torch_threads=8,
            denoiser_runtime="tensorrt",
            tensorrt_engine_directory="models/tensorrt-engines",
            # User decision: the CC3M/SS1M pools are generated without the SD1.4
            # safety checker, so every caption gets an image (with it, about 1 caption in 400
            # lost all three attempts to a blanked frame and the stage stopped). The checker only
            # blanks frames, so the other images are the ones the checked pipeline would write;
            # the pool stays on local disk and is never published.
            safety_checker=False,
        )
    )
    # The render bank and its recipe and the render selector.
    render: RenderConfig = field(default_factory=RenderConfig)
    render_execution: GenerationExecutionConfig = field(default_factory=render_execution_default)
    # The SD1.4 redraw of the repair_sd14 arm: a bank and a seed stream of its own.
    redraw: RedrawConfig = field(default_factory=RedrawConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    # The captioners' recipes; a stage reads the one ``[training] captioner`` names.
    pcmnet: PcmnetConfig = field(default_factory=PcmnetConfig)
    viecap: ViecapConfig = field(default_factory=ViecapConfig)
    path: str = ""  # the profile it was read from (not part of the schema)

    def __post_init__(self) -> None:
        if self.redraw.base_seed == self.sd_pool.base_seed:
            raise ValueError(
                "[redraw] base_seed equals [sd_pool] base_seed: the redraw of a caption would be "
                "the pool's picture again; give the redraw a seed stream of its own"
            )

    @property
    def captioner_recipe(self) -> CaptionerRecipe:
        """The recipe section of the captioner the profile trains (``[training] captioner``);
        ``profile_validation`` checks that the name is registered and has a section."""
        return getattr(self, self.training.captioner)

    def render_bank_path(self, root: Path | str, renderer: str) -> Path:
        """The bank directory of ``renderer`` (``flux4b``: ``[render]``; ``sd14``: ``[redraw]``)
        for this source."""
        if renderer not in RENDERERS:
            raise ValueError(f"Unknown renderer {renderer!r}; choose from {RENDERERS}")
        section = self.render if renderer == FLUX_4B else self.redraw
        return section.bank_path(root, self.source.name)

    @property
    def identity(self) -> str:
        """SHA-256 of the resolved configuration without the host keys and the recipe of the
        captioner the profile does not train (``config.scopes``): what the receipts of stages 05
        to 07 and the protocol record carry; compared only to warn."""
        resolved = to_dict(self)
        return hash_json(section_view(resolved, identity_sections(resolved)))

    @property
    def shared_identity(self) -> str:
        """SHA-256 of the sections that can change the products of stages 01-04 (scope ``SHARED``
        of ``config.scopes``, without the host keys and ``NOT_SHARED_KEYS``: the smoke flag and the
        names of the run, the study and the record): what the receipts of those stages carry. The
        profile of the other captioner of a source differs from this one in ``identity`` only, so
        it finds those stages unchanged."""
        return hash_json(section_view(to_dict(self), SHARED_SECTIONS, left_out=NOT_SHARED_KEYS))

    @property
    def own_benchmark(self) -> str:
        """The source's own benchmark: the first of ``[evaluation] benchmarks``. Its Karpathy
        validation split is the real-image reference of stage 02 (and stage 02's data metrics), the
        decoder vocabulary is the catalog's entry of this name, and its CIDEr on its evaluated
        split chooses the best window a fit keeps. It does not choose the training data: a
        released pool is the pool of ``[source] name``, which ``profile_validation`` requires to be
        this benchmark."""
        return self.evaluation.benchmarks[0]

    @property
    def run_name(self) -> str:
        """The name of the run tree: ``[experiment] run``, or the source's name when it is empty."""
        return self.experiment.run or self.source.name

    def run_directory(self, root: Path) -> Path:
        """``runs/<study_id>/<run>``: one tree per run. The two captioners of a source share it
        (stages 01-04 once); stages 05 and 06 add the captioner as a directory level."""
        return root / RUNS_DIRECTORY / self.experiment.study_id / self.run_name


def to_dict(config: Any) -> Any:
    """Plain JSON-ready form of a configuration (dataclasses, tuples -> lists)."""
    if dataclasses.is_dataclass(config):
        return {
            item.name: to_dict(getattr(config, item.name))
            for item in dataclasses.fields(config)
            if item.name != "path"
        }
    if isinstance(config, (list, tuple)):
        return [to_dict(item) for item in config]
    if isinstance(config, dict):
        return {key: to_dict(value) for key, value in config.items()}
    return config
