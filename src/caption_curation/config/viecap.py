"""The settings of the second captioner, SYN-ViECap (``ViecapConfig``, ``[viecap]``).

Only profiles with ``[training] captioner = "viecap"`` read this section; the PCM-Net profiles never
look at it. Every default is the value of the ViECap paper (Fei et al., ICCV 2023) or of its
released code; the settings are not tuned. The reported checkpoint of a fit is the window with the
highest CIDEr on the benchmark's own test split (``evaluation.selection``).

``[viecap.model]`` is the network (``ViecapModelConfig``: GPT-2 base and the mapping network, saved
with every checkpoint); ``[viecap.retrieval.<benchmark>]`` is the entity vocabulary, the
probability threshold and the search the decode of that benchmark uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

from .captioner import CaptionerRecipe

VOCABULARIES = ("vgoi", "coco80", "openimages")
SEARCHES = ("beam", "greedy")  # the two searches of the release: ``beam_size`` hypotheses, or one


def _is_probability(value: object) -> bool:
    """Whether ``value`` is a number in ``[0, 1]``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


@dataclass(frozen=True)
class ViecapModelConfig:
    """Everything that defines the network; saved with every checkpoint so that a frozen fit is
    rebuilt without the project configuration. The defaults are GPT-2 base and the mapping network
    of the ViECap paper."""

    # --- GPT-2 base ---------------------------------------------------------------------------
    vocab_size: int = 50257
    context_length: int = 1024  # positions of GPT-2's context window
    width: int = 768  # also the width of the mapping network
    depth: int = 12  # transformer blocks of GPT-2
    heads: int = 12  # attention heads of GPT-2
    dropout: float = 0.1  # embedding, residual and attention dropout of GPT-2 (its own default)
    # --- the mapping network (``models.viecap_mapping``: the release's) --------------------------
    clip_dim: int = 512
    prefix_tokens: int = 10  # soft prompt length L
    projector_layers: int = 8  # layers of the mapping network
    projector_heads: int = 8  # attention heads of the mapping network
    # Hidden width of the ReLU feed-forward network of a mapping-network layer, in ``width``s.
    projector_mlp_ratio: int = 2

    def __post_init__(self) -> None:
        checks = {
            "width must be divisible by heads": self.heads > 0 and self.width % self.heads == 0,
            "width must be divisible by projector_heads": (
                self.projector_heads > 0 and self.width % self.projector_heads == 0
            ),
            "prefix_tokens, projector_layers and projector_mlp_ratio must be positive": min(
                self.prefix_tokens, self.projector_layers, self.projector_mlp_ratio
            )
            > 0,
        }
        for message, holds in checks.items():
            if not holds:
                raise ValueError(f"ViecapModelConfig: {message}")


@dataclass(frozen=True)
class RetrievalEntry:
    """How a benchmark is decoded: the entity vocabulary, the probability at or above which a class
    counts as present and the search that writes the caption."""

    vocabulary: str
    # A class counts as present when its probability is at or above this.
    threshold: float
    # "beam" (the release's beam search of ``beam_size`` hypotheses) or "greedy" (its greedy one).
    search: str

    def __post_init__(self) -> None:
        if self.vocabulary not in VOCABULARIES:
            raise ValueError(f"RetrievalEntry: the vocabulary must be one of {VOCABULARIES}")
        if not _is_probability(self.threshold):
            raise ValueError("RetrievalEntry: the threshold must lie in [0, 1]")
        if self.search not in SEARCHES:
            raise ValueError(f"RetrievalEntry: the search must be one of {SEARCHES}")


def _retrieval_defaults() -> dict[str, RetrievalEntry]:
    """The decode of each benchmark of a COCO-trained model in the release's evaluation scripts and
    README: the COCO vocabulary, 0.4 and the beam search on the COCO test; VGOI and 0.2 on the
    others, with the beam search on NoCaps and the greedy search on the Flickr30k test
    (``eval_flickr30k.sh`` sets ``--using_greedy_search``; its README command passes
    ``--threshold 0.2`` for COCO to Flickr30k). The release decodes a Flickr30k-trained model on
    COCO with 0.2 and the greedy search and on Flickr30k with 0.3 and the greedy search.
    ``search``, ``beam_size`` and ``max_length`` are outside the identity of a fit on purpose (they
    change how a finished model is decoded, not its weights), like the whole ``retrieval``
    table."""
    return {
        "coco": RetrievalEntry("coco80", 0.4, "beam"),
        "flickr30k": RetrievalEntry("vgoi", 0.2, "greedy"),
        "nocaps": RetrievalEntry("vgoi", 0.2, "beam"),
    }


@dataclass(frozen=True)
class ViecapConfig(CaptionerRecipe):
    """The settings of the ViECap captioner (``[viecap]``)."""

    title: ClassVar[str] = "SYN-ViECap"

    # --- the recipe: ViECap Table 9 (batch 80) and the release's main.py (transformers.AdamW with
    # its defaults betas .9/.999, epsilon 1e-6, no weight decay; 5,000 warm-up steps and a linear
    # decay to the last step; no gradient clipping) and its
    # decoding (the release's beam 5 and 64 BPE tokens, in chunks of 128 images: the key-value
    # cache of five beams of 512 images would take 16 GB) -------------------------------------
    batch_size: int = 80
    warmup_steps: int = 5000  # steps of the linear learning-rate warm-up
    adam_beta1: float = 0.9  # AdamW beta1
    adam_beta2: float = 0.999  # AdamW beta2
    adam_epsilon: float = 1e-6  # AdamW epsilon (the default of ``transformers.AdamW``)
    beam_size: int = 5  # beams of the decode
    max_length: int = 64  # BPE tokens of the longest decoded caption (the release's max_len)
    decode_batch_size: int = 128  # images per decode batch
    # Peak learning rate: reached after the warm-up, then decayed linearly to the last step.
    learning_rate: float = 2e-5
    weight_decay: float = 0.0  # AdamW weight decay (the release's default: none)

    # --- the language model (pinned snapshot, fetched by tools/fetch_hf_snapshot.py) ----------
    gpt2_repo: str = "openai-community/gpt2"
    # Pinned 40-character commit of the GPT-2 snapshot.
    gpt2_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    # The network around it (``[viecap.model]``).
    model: ViecapModelConfig = field(default_factory=ViecapModelConfig)

    # --- the entity prompt --------------------------------------------------------------------
    mask_probability: float = 0.4  # independent drop of every entity of a training caption
    # The entities of a training caption are its first ``max_entities`` NN/NNS lemmas after the
    # release's filter (person words become "person"; the others stay when they are single-word
    # Visual Genome objects and no stop word), then each is dropped with ``mask_probability``.
    max_entities: int = 10  # nouns of a training caption the filter looks at (the release's 10)

    # --- retrieval of the entities at inference -----------------------------------------------
    # One explicit entry per benchmark that is decoded; a benchmark without an entry is an error
    # (``profile_validation``), there is no catch-all. A profile's table adds or replaces entries
    # (the loader merges it into these defaults) and cannot remove one.
    retrieval: dict[str, RetrievalEntry] = field(default_factory=_retrieval_defaults)
    retrieval_top_k: int = 3  # entities kept: the top-k classes whose probability passes the bar
    retrieval_temperature: float = 0.01  # softmax temperature of the cosine over the vocabulary
    # Where the entity vocabularies are kept (from the project root).
    vocabulary_directory: str = "data/raw/viecap_vocabulary"

    outside_identity: ClassVar[tuple[str, ...]] = (
        *CaptionerRecipe.outside_identity,
        "retrieval",
        "retrieval_top_k",
        "retrieval_temperature",
        "vocabulary_directory",
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        checks = {
            "learning_rate must be positive": self.learning_rate > 0.0,
            "weight_decay must not be negative": self.weight_decay >= 0.0,
            "mask_probability must lie in [0, 1]": _is_probability(self.mask_probability),
            "max_entities must not be negative": self.max_entities >= 0,
            "retrieval_top_k must be positive": self.retrieval_top_k > 0,
            "retrieval_temperature must be positive": self.retrieval_temperature > 0.0,
        }
        for message, holds in checks.items():
            if not holds:
                raise ValueError(f"ViecapConfig: {message}")

    def check_benchmarks(self, benchmarks: Sequence[str]) -> None:
        for name in benchmarks:
            self.retrieval_entry(name)

    def pinned_snapshots(self) -> tuple[tuple[str, str, str], ...]:
        return (("gpt2", self.gpt2_repo, self.gpt2_revision),)

    def retrieval_entry(self, benchmark: str) -> RetrievalEntry:
        """The entity retrieval of a benchmark's decode; an unknown benchmark is an error."""
        if benchmark not in self.retrieval:
            raise ValueError(
                f"ViecapConfig: no retrieval entry for the benchmark {benchmark!r}; "
                f"the entries are {sorted(self.retrieval)}"
            )
        return self.retrieval[benchmark]
