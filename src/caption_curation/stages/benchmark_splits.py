"""The evaluated splits of the benchmarks, read once and the same way by stages 05 and 06.

A split is a benchmark's images, references and reference corpus with its stage-02 CLIP features,
or one subset of a benchmark (NoCaps: in, near, out) as a corpus of its own images and references.
``load_split`` is the only reader of ``references.json``, ``subsets.json``, the stage-01 image
table and the reference-corpus cache in stages 05 and 06 (the report reads ``references.json`` for
its own tables). The windows of a fit decode and score ``window_benchmarks``;
stage 06 re-scores the stored predictions against ``EvalSplits``. Both are built from the same
``EvalSplit``, so the references, the image order and the document frequencies of the two stages
cannot differ.
"""

from __future__ import annotations

from ..benchmarks import benchmark_spec, parent_of, subset_images
from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.tables import ImageTable
from ..evaluation.selection import SELECTION_METRIC
from ..evaluation.splits import EvalSplit
from ..metrics.coco import CaptionScores, prepare_references, score_captions
from ..training.windows import Scorer, SubsetScorer, WindowBenchmark
from ..utils.integrity import require
from ..utils.io import read_json
from . import layout
from .layout import METRIC_CACHE


def require_benchmarks(ctx: RunContext) -> None:
    """The evaluated split of every benchmark of ``[evaluation] benchmarks`` is prepared (stage 01)
    and encoded (stage 02): checked before the first fit starts, so that a missing one stops the
    stage here and not at the end of the first window."""
    for name in ctx.config.evaluation.benchmarks:
        spec = benchmark_spec(name)
        directory = layout.benchmark_dir(ctx, name, spec.split)
        for needed in ("references.json", *(("subsets.json",) if spec.subsets else ())):
            require(
                (directory / needed).is_file(),
                f"The {spec.split} split of {name!r} is not prepared for this source: "
                f"{directory} has no {needed}",
                repair="Rerun stage 01 (prepare) and stage 02 (features_assignment) with this "
                "profile, or take the benchmark out of [evaluation] benchmarks",
            )
        features = layout.split_features_dir(ctx.require("features_assignment"), name, spec.split)
        require(
            (features / "index.json").is_file(),
            f"The CLIP features of the {spec.split} split of {name!r} are missing from stage 02",
            repair="Rerun stage 02 (features_assignment) with this profile",
        )


def load_split(ctx: RunContext, domain: str) -> EvalSplit:
    """The split of ``domain`` (a benchmark or one of its subsets): image IDs in the order of the
    stage-01 table, their references, the tokenized reference corpus and, for a benchmark, its
    stage-02 CLIP features (a subset has none)."""
    spec, subset = parent_of(domain)
    directory = layout.benchmark_dir(ctx, spec.name, spec.split)
    table = ImageTable.load(directory)
    references = read_json(directory / "references.json")
    require(
        set(references) == set(table.ids),
        f"{directory} references do not match its images",
        repair="Rerun the prepare stage",
    )
    cache = ctx.path(METRIC_CACHE)
    if subset is None:
        features = layout.split_features_dir(
            ctx.require("features_assignment"), spec.name, spec.split
        )
        corpus = prepare_references(references, cache_directory=cache)
        return EvalSplit(domain, table.ids, references, corpus, FeatureStore.open(features))
    ids = subset_images(table.ids, read_json(directory / "subsets.json"), subset)
    references = {image: references[image] for image in ids}
    corpus = prepare_references(references, cache_directory=cache)
    return EvalSplit(domain, ids, references, corpus, None)


class EvalSplits(dict[str, EvalSplit]):
    """The splits by domain, each read on first use and kept for the next fit."""

    def __init__(self, ctx: RunContext) -> None:
        super().__init__()
        self.ctx = ctx

    def __missing__(self, domain: str) -> EvalSplit:
        split = self[domain] = load_split(self.ctx, domain)
        return split


def window_scorer(split: EvalSplit) -> Scorer:
    """CIDEr on the reference corpus of ``split``, which is tokenized once and reused for every
    window."""

    def score(predictions: dict, references: dict) -> CaptionScores:
        return score_captions(
            predictions, references, metrics=(SELECTION_METRIC,), corpus=split.corpus
        )

    return score


def window_benchmarks(ctx: RunContext) -> tuple[WindowBenchmark, ...]:
    """The benchmarks decoded after every window: the evaluated split of each of ``[evaluation]
    benchmarks``, the source's own first, each with a scorer on its own reference corpus (and one
    per subset)."""
    require_benchmarks(ctx)
    splits = EvalSplits(ctx)
    benchmarks = []
    for name in ctx.config.evaluation.benchmarks:
        spec = benchmark_spec(name)
        subsets = {}
        for subset in spec.subsets:
            part = splits[spec.subset_domain(subset)]
            subsets[subset] = SubsetScorer(tuple(part.image_ids), window_scorer(part))
        split = splits[name]
        benchmarks.append(WindowBenchmark(spec, split, window_scorer(split), subsets))
    return tuple(benchmarks)
