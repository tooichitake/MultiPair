"""The rows of the hyper-parameter table: for each setting a label and the sentence that prints it
from the resolved configuration (``Setup``), the values the other records add and the published
recipe of the baseline captioner. The sentences hold only words and the format of a number; every
number is read from the configuration or a record when the table is built
(``tables_hyperparameters``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..data.viecap_vocabulary import PROMPT_TEMPLATES
from .errors import MissingCellError
from .latex import cite, escape
from .numbers import Format
from .paper_layout import COCO, SYNC
from .table_arms import captioner_title, title
from .table_kit import number, source_title

# Display names of pinned models whose id is not the name the paper uses, with the citation of the
# model (the cite keys are those of the paper's bibliography).
MODEL_NAMES = {
    "openai/clip-vit-base-patch32": "CLIP ViT-B/32" + cite("clip"),
    "gpt2": "GPT-2" + cite("gpt2"),
}
# The cite keys of the other works the rows name (the first mention in the table cites them).
CITES = {
    "flux": "flux",
    "ridge": "ridge",
    "siglip2": "siglip2",
    "sbert": "allminilm",
    "adam": "adam",
    "adamw": "adamw",
    "schedule": "transformer",
    "visual_genome": "visualgenome",
    "open_images": "openimages",
}
# The words for the coded values of the configuration.
PRECISION_NAMES = {"bf16": "bfloat16 mixed precision", "fp32": "single precision"}
WEIGHT_NAMES = {"fp8": "8-bit floating-point weights", "bf16": "bfloat16 weights"}
# The words for the entity vocabularies of the configuration (their class counts are records).
VOCABULARY_NAMES = {
    "coco80": "COCO categories",
    "vgoi": f"Visual Genome, COCO, and Open Images{cite(CITES['open_images'])} objects",
    "openimages": f"Open Images{cite(CITES['open_images'])} objects",
}
# The authors' value of a setting, named in the cell of the recipe it differs from.
ORIGINAL = "original recipe"
SHARE0, SHARE1, SHARE2 = (Format(digits, percent=True) for digits in (0, 1, 2))


def count(value: float) -> str:
    return number(value, 0, thousands=True)


def sci(value: float) -> str:
    r"""A small constant as LaTeX math: ``5e-09`` is ``5\times10^{-9}``, ``1e-08`` ``10^{-8}``."""
    mantissa, exponent = f"{value:.0e}".split("e")
    prefix = "" if mantissa == "1" else rf"{mantissa}\times"
    return rf"{prefix}10^{{{int(exponent)}}}"


def _siglip(s: Setup) -> str:
    """The retrieval encoder as the paper names it: ``timm/ViT-B-16-SigLIP2-256`` is SigLIP2
    ViT-B/16 at 256x256."""
    backbone, resolution = str(s("models", "siglip_id")).split("/")[-1].rsplit("-SigLIP2-", 1)
    model, _, patch = backbone.rpartition("-")
    return rf"SigLIP2 {model}/{patch} at ${resolution}\times{resolution}$"


def _weight_decay(value: float) -> str:
    return "no weight decay" if value == 0 else f"weight decay {value}"


def _viecap_decoding(s: Setup) -> str:
    """The search of every benchmark as the ``[viecap.retrieval]`` table names it: the beam search
    on some benchmarks, the greedy search on others, and the token limit."""
    searches = {
        "beam": f"beam search of beam size {s.recipe('beam_size')}",
        "greedy": "greedy search",
    }
    used = [
        f"{searches[name]} on {listed(titles)}"
        for name, titles in _by_benchmark(s, "search").items()
    ]
    return f"{', '.join(used)}, at most {s.recipe('max_length')} tokens"


def _by_benchmark(s: Setup, field: str) -> dict[Any, list[str]]:
    """The benchmarks of the ``[viecap.retrieval]`` table by the value of one field of their entry,
    in the order of the table: ``{"coco80": ["COCO"], "vgoi": ["Flickr30k", "NoCaps"]}``."""
    groups: dict[Any, list[str]] = {}
    for (section, key), value in s.settings.items():
        parts = key.split(".")
        if section == s.captioner and parts[0] == "retrieval" and parts[-1] == field:
            groups.setdefault(value, []).append(source_title(parts[1]))
    return groups


def _entity_retrieval(s: Setup) -> str:
    """The entities of a test image: a CLIP classification over each benchmark's vocabulary with
    the release's prompt templates, the top classes whose probability passes the benchmark's
    threshold (the release is named once, in the entity prompt row above)."""
    vocabularies = [
        f"the {count(s('derived', f'vocabulary_classes.{name}'))} {VOCABULARY_NAMES[name]} "
        f"on {listed(titles)}"
        for name, titles in _by_benchmark(s, "vocabulary").items()
    ]
    thresholds = [
        f"{value:g} on {listed(titles)}" for value, titles in _by_benchmark(s, "threshold").items()
    ]
    return (
        f"CLIP classification with the {len(PROMPT_TEMPLATES)} prompt templates "
        f"over {listed(vocabularies)}; at most {s.recipe('retrieval_top_k')} entities whose "
        f"probability at softmax temperature {s.recipe('retrieval_temperature'):g} is at least "
        f"{listed(thresholds)}"
    )


def listed(items: list[Any]) -> str:
    """``a``, ``a and b``, ``a, b, and c``: a list with the serial comma (IEEE style)."""
    texts = [str(item) for item in items]
    if len(texts) <= 2:
        return " and ".join(texts)
    return ", ".join(texts[:-1]) + ", and " + texts[-1]


@dataclass
class Setup:
    """What one captioner's block prints: the resolved settings of its COCO profile as
    ``setup(section, key)`` and the values the other records add (``setup.extra(name)``)."""

    captioner: str
    settings: dict[tuple[str, str], Any]
    extras: dict[str, Any]

    def __call__(self, section: str, key: str) -> Any:
        if (section, key) not in self.settings:
            raise MissingCellError(
                "tab_hyperparameters", f"{section}.{key}", self.captioner, where="no such setting"
            )
        return self.settings[section, key]

    def recipe(self, key: str) -> Any:
        """A setting of the captioner's own section (the section is named after the captioner)."""
        return self(self.captioner, key)

    def extra(self, name: str) -> Any:
        if name not in self.extras:
            raise MissingCellError(
                "tab_hyperparameters", name, self.captioner, where="no such value"
            )
        return self.extras[name]

    def seeds(self) -> list[int]:
        return json.loads(self("training", "seeds"))


Entry = tuple[str, Callable[[Setup], str]]
RECIPE = (
    "recipe"  # the setting of the text rows of ``literature.csv`` that hold the published recipe
)


def _generator(s: Setup) -> str:
    guidance = s("render", "guidance_scale")
    weights = WEIGHT_NAMES[s("render_execution", "transformer_variant")]
    return (
        f"{escape(str(s('render', 'model_id')).split('/')[-1])}{cite(CITES['flux'])}, {weights}, "
        f"{s('render', 'num_inference_steps')} steps, "
        f"{'no guidance' if guidance == 1.0 else f'guidance {guidance:g}'}, "
        rf"${s('render', 'width')}\times{s('render', 'height')}$"
    )


RENDERING: tuple[Entry, ...] = (
    ("Generator", _generator),
    (r"Budget $\rho$", lambda s: f"{SHARE0.printed(s.extra('share'))} of the captions"),
    (
        "Pilot set",
        lambda s: f"{count(s('selection', 'pilot_size'))} uniformly sampled captions",
    ),
    (
        "Predictor",
        lambda s: (
            f"ridge regression{cite(CITES['ridge'])}, penalty chosen by leave-one-out "
            "cross-validation on the pilot set"
        ),
    ),
    (
        "Inputs",
        lambda s: (
            f"{s.extra('features')} statistics and the SigLIP2{cite(CITES['siglip2'])} text "
            "embedding"
        ),
    ),
    (
        r"Distance $d(c)$",
        lambda s: (
            f"{s('selection', 'num_clusters')} $k$-means centers of the SigLIP2 text embeddings"
        ),
    ),
    (
        "Rank sum",
        lambda s: "equal values share their mean rank; equal sums are ordered at random",
    ),
    (
        "Poorly matched group",
        lambda s: (
            f"first {SHARE2.printed(s('selection', 'poor_match_share'))} of the captions by rank "
            "sum "
            f"among the {SHARE1.printed(s('selection', 'poor_match_pool_share'))} with the lowest "
            r"$s^{\star}(c)$"
        ),
    ),
    (
        "Long-caption group",
        lambda s: (
            r"$\ell$ from the budget, words separated by white space, "
            rf"$\ell={s('derived', 'long_caption_min_words')}$ on {source_title(COCO)}"
        ),
    ),
)
PAIRING: tuple[Entry, ...] = (
    (
        "Retrieval",
        lambda s: (
            f"{_siglip(s)}, {s('sync', 'forward_k')} candidates, "
            f"{s('sync', 'reverse_k')} reverse captions"
        ),
    ),
    (
        "Alignment score",
        lambda s: (
            f"{escape(str(s('models', 'sbert_id')).split('/')[-1])}{cite(CITES['sbert'])} "
            "sentence embeddings"
        ),
    ),
    (
        "Retention",
        lambda s: f"{SHARE0.printed(s('sync', 'keep_ratio'))} of the captions, as in {title(SYNC)}",
    ),
    (
        r"Reuse weight $w^{\star}$",
        lambda s: f"knee point, {number(s('derived', 'reuse_weight'), 3)} on {source_title(COCO)}",
    ),
    (
        "Related images",
        lambda s: f"up to {s.extra('other_pictures')}, one further flow each",
    ),
)


def _model_name(repo: str) -> str:
    name = repo.split("/")[-1]
    return MODEL_NAMES.get(name, escape(name))


def _precision(s: Setup) -> str:
    return PRECISION_NAMES[s("training", "precision")]


# The recipe of the baseline captioner: the published recipe (``literature.csv``) is named
# ``original recipe`` where the paper compares ("original recipe: 10\,000").
BASELINE_RECIPE: tuple[Entry, ...] = (
    (
        "Captioner",
        lambda s: (
            f"{captioner_title(s.captioner)}, "
            f"{MODEL_NAMES.get(s('models', 'clip_id'), s('models', 'clip_id'))}"
        ),
    ),
    (
        "Optimizer",
        lambda s: (
            rf"Adam{cite(CITES['adam'])}, $\beta_1={s.recipe('adam_beta1')}$, "
            rf"$\beta_2={s.recipe('adam_beta2')}$, "
            rf"$\epsilon={sci(s.recipe('adam_epsilon'))}$"
        ),
    ),
    (
        "Schedule",
        lambda s: (
            f"warm-up schedule of the Transformer{cite(CITES['schedule'])}, "
            f"{count(s.recipe('warmup_steps'))} warm-up steps; "
            f"{ORIGINAL}: {count(s.extra('published_warmup'))}"
        ),
    ),
    (
        "Batch size and precision",
        lambda s: (
            f"{s.recipe('batch_size')}, {_precision(s)}; {ORIGINAL}: "
            f"batch size {number(s.extra('published_batch'), 0)}"
        ),
    ),
    (
        "Steps",
        lambda s: (
            f"{count(s('derived', 'total_steps'))} on {source_title(COCO)}; {ORIGINAL}: "
            f"{number(s.extra('published_epochs'), 0)} epochs"
        ),
    ),
    (
        "Decoding",
        lambda s: (
            f"beam search, beam size {s.recipe('beam_size')}, at most "
            f"{s.recipe('max_length')} tokens"
        ),
    ),
    ("Seeds", lambda s: listed(s.seeds())),
)
# The second captioner's recipe: ViECap's own (AdamW, a linear warm-up and decay, entity prompts).
OTHER_RECIPE: tuple[Entry, ...] = (
    (
        "Captioner",
        lambda s: f"{captioner_title(s.captioner)}, {_model_name(str(s.recipe('gpt2_repo')))}",
    ),
    (
        "Optimizer",
        lambda s: (
            rf"AdamW{cite(CITES['adamw'])}, $\beta_1={s.recipe('adam_beta1')}$, "
            rf"$\beta_2={s.recipe('adam_beta2')}$, "
            rf"$\epsilon={sci(s.recipe('adam_epsilon'))}$, "
            f"{_weight_decay(s.recipe('weight_decay'))}"
        ),
    ),
    (
        "Schedule",
        lambda s: (
            f"linear warm-up of {count(s.recipe('warmup_steps'))} steps "
            rf"to the peak learning rate ${sci(s.recipe('learning_rate'))}$, then linear decay"
        ),
    ),
    (
        "Batch size and precision",
        lambda s: f"{s.recipe('batch_size')}, {_precision(s)}",
    ),
    (
        "Steps",
        lambda s: (
            f"{count(s('derived', 'total_steps'))} on {source_title(COCO)}; {ORIGINAL}: "
            f"{number(s.extra('published_epochs'), 0)} epochs"
        ),
    ),
    ("Decoding", _viecap_decoding),
    (
        "Entity prompt",
        lambda s: (
            f"the first {s.recipe('max_entities')} nouns of a training caption, filtered by the "
            f"Visual Genome{cite(CITES['visual_genome'])} objects of the ViECap release, each "
            "dropped with probability "
            f"{s.recipe('mask_probability')}"
        ),
    ),
    ("Entity retrieval", _entity_retrieval),
    ("Seeds", lambda s: listed(s.seeds())),
)
