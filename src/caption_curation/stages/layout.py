"""Where each stage writes its outputs (relative to its stage directory) and how others find them.

The tree of a run is ``runs/<study_id>/<run>/``; ``<c>`` is the captioner of the profile
(``pcmnet``, ``viecap``): the two captioners of a source share stages 01-04 and have a directory
of their own in stages 05 and 06 (``RunContext.stage_directory``).

01_prepare/             tables/ (captions.jsonl, images.jsonl, category_share.json), tokens/,
                        benchmarks/<name>/<split>/ (the evaluated split of every benchmark and the
                        own benchmark's validation split), assets.json, data_dictionary.json
02_features_assignment/ features/ (pool feature store), splits/<name>/<split>/ (CLIP feature stores
                        of those splits), prefix/ (retrieval and round-trip arrays), tradeoff/,
                        metrics/, methods/<method>/pairs.npz
03_selection/           identity.json, pilot/ (rows.npy, labels.npz, renders/: the pilot's feature
                        view of the render bank), features.npz + columns.json, model/, ranking/
                        (predicted_gain.npy, score.npy, order.npy), figures/, summary.json
04_pairing/<m>/         identity.json, renders.npz (the arm's render set; image row = pool size +
                        position), features/ (view of the bank rows of those renders),
                        front_end.json (where the candidate graph came from), tradeoff/ (weight
                        search), first_pass/ (first flow, kept pairs), pairs.npz, summary.json,
                        metrics/
04_pairing/front_ends/<key>/   the SynC front end over a pool of SD pictures plus a render set
                        (retrieval/, scores/, candidates.npz), shared by the arms with that pool
05_training/<c>/<m>/    seed_<seed>/ (checkpoints: the weights of the best and of the last
                        window; windows/window_NN/<benchmark>/; events; job.json), summary.json,
                        data_dictionary.json
06_evaluation/<c>/<m>/  review/, selection.json and .csv, windows.csv, readings.csv,
                        seed_<seed>/<domain>/, summary.json, data_dictionary.json
07_audit/               judge/ (ratings per pair, shared by the arms), one stage of the source
                        (receipt, events, logs here), <m>/ for each arm of [audit] arms (panel.json,
                        judge.json, summary.json, diversity.json, key/, data_dictionary.json,
                        human/)

The data dictionaries of the stage outputs are in ``dictionaries``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.pairs import Pairs
from ..data.tables import CaptionTable, ImageTable
from ..registry import method_spec
from ..training.windows import window_directory
from ..utils.integrity import require
from ..utils.io import hash_json, read_json, write_json

TABLES, TOKENS, BENCHMARKS, ASSETS = "tables", "tokens", "benchmarks", "assets.json"
CATEGORY_SHARE = "category_share.json"  # 01_prepare/tables/: the training share of each COCO object
METRICS = "metrics"  # data-side metrics of pairs (stage 02 per method, stage 04 per arm)
SPACY_MODEL = (
    "models/spacy/en_core_web_sm"  # pinned local spaCy pipeline (concept coverage, ViECap nouns)
)
CONCEPT_CACHE = "data/interim/concepts"
METRIC_CACHE = "data/interim/official_metrics"  # PTB-tokenized reference corpora (stages 05, 06)
IDENTITY = "identity.json"
# What the run context writes into a stage directory before the stage's own products.
STAGE_FILES = frozenset(
    {"receipt.json", "config.json", "events.jsonl", "invocations.jsonl", "warnings.jsonl"}
    | {"logs", "notebooks"}
)
FEATURES, SPLITS, PREFIX, TRADEOFF, METHODS = (
    "features",
    "splits",
    "prefix",
    "tradeoff",
    "methods",
)
FRONT_ENDS = "front_ends"
CAPTION_BEST = "caption_best.npz"  # 02_features_assignment/: every caption's best round-trip score
PILOT, MODEL, RANKING, FIGURES = "pilot", "model", "ranking", "figures"  # 03_selection/
# The stage-03 products stage 04 reads.
PILOT_ROWS = "rows.npy"  # 03_selection/pilot/
RANKING_FILE = "order.npy"  # 03_selection/ranking/: the learned order
PREDICTED_GAIN_FILE, SCORE_FILE = "predicted_gain.npy", "score.npy"  # 03_selection/ranking/
RENDER_ROWS = "renders.npz"  # 04_pairing/<arm>/: the arm's render set
FIRST_PASS = "first_pass"  # 04_pairing/<arm>/: the first flow's pairs and the kept ones


def prepare_dir(ctx: RunContext) -> Path:
    return ctx.require("prepare")


def benchmark_dir(ctx: RunContext, name: str, split: str) -> Path:
    """The prepared split ``split`` of benchmark ``name`` (stage 01: images, references)."""
    return prepare_dir(ctx) / BENCHMARKS / name / split


def own_validation_dir(ctx: RunContext) -> Path:
    """The Karpathy validation split of the source's own benchmark: stage 02 encodes it with the
    pool (one CLIP image bank, and the real-image reference of the pairing metrics). Nothing
    decodes it and nothing chooses on it."""
    return benchmark_dir(ctx, ctx.config.own_benchmark, "validation")


def pairs_path(ctx: RunContext, method: str) -> Path:
    """The ``pairs.npz`` of a method, from the stage that produces it."""
    spec = method_spec(method)
    if spec.producer == "pairing":
        return ctx.require("pairing", method) / "pairs.npz"
    return method_dir(ctx.require(spec.producer), method) / "pairs.npz"


def judge_dir(ctx: RunContext) -> Path:
    """``07_audit/judge``: the ratings of the source, kept once per (caption, picture) pair and
    shared by the arms (``records/``, the engine's working files)."""
    return ctx.stage_directory("audit") / "judge"


def selection_dir(ctx: RunContext) -> Path:
    """The output of the finished selection stage (stage 03)."""
    return ctx.require("selection")


def front_end_dir(ctx: RunContext, key: str) -> Path:
    """The front end shared by the arms whose pool (SD pictures plus renders) has this key."""
    return ctx.stage_directory("pairing") / FRONT_ENDS / key


def split_features_dir(stage_dir: Path, name: str, split: str) -> Path:
    """Feature store of a benchmark split that stage 02 encodes (``stage_dir`` is its directory)."""
    return stage_dir / SPLITS / name / split


def method_dir(stage_dir: Path, method: str) -> Path:
    """``methods/<method>`` of a stage that produces several methods' pairs."""
    return stage_dir / METHODS / method


def reading_dir(arm_directory: Path, seed: int, domain: str) -> Path:
    """The reading of one fit in one domain: the window the selection rule chose, its scores and
    its extended metrics (stage 06)."""
    return arm_directory / f"seed_{seed}" / domain


def fit_dir(ctx: RunContext, method: str, seed: int) -> Path:
    return ctx.stage_directory("training", method) / f"seed_{seed}"


def window_benchmark_dir(fit_directory: Path, window: int, benchmark: str) -> Path:
    """What a fit stored for one benchmark at one window (``predictions.jsonl``, ``scores.npz``)."""
    return window_directory(fit_directory, window) / benchmark


def pool_tables(ctx: RunContext) -> tuple[CaptionTable, ImageTable]:
    """The captions and the pool of the prepare stage: one image per caption, in caption order."""
    prepare = prepare_dir(ctx)
    captions = CaptionTable.load(prepare / TABLES)
    pool = ImageTable.load(prepare / TABLES)
    require(
        len(captions) == len(pool)
        and bool(np.array_equal(pool.caption_rows, np.arange(len(pool)))),
        "The pool must hold one image per caption in caption order",
        repair="Rerun the prepare stage",
    )
    return captions, pool


def sync_min_score(stage02: Path) -> float:
    """The lowest round-trip score ``sync`` keeps in stage 02 (COCO: 0.75390625): the source's
    ``min_score``, the exit line of the first flow and the bar of the selector's feature columns."""
    return float(Pairs.load(method_dir(stage02, "sync") / "pairs.npz").score.min())


def pool_features(ctx: RunContext) -> FeatureStore:
    """The pool feature store of stage 02 (captions, pool images and the CLIP head)."""
    return FeatureStore.open(ctx.require("features_assignment") / FEATURES)


def whole_file(store: FeatureStore, name: str) -> Path:
    """The ``.npy`` file behind array ``name`` of a store that holds it as one whole file (the
    pool store's caption embeddings and SigLIP2 image rows)."""
    entry = store.index["arrays"][name]
    (segment,) = entry["segments"]
    array = store[name]
    require(
        not entry.get("row_map") and segment["start"] == 0 and segment["stop"] == len(array),
        f"Feature array {name} of {store.directory} is not one whole file",
        repair="Rerun stage 02 (features_assignment)",
    )
    file = Path(segment["file"])
    return file if file.is_absolute() else store.directory / file


def check_identity(directory: Path, identity: dict, *, repair: str) -> bool:
    """Compare ``identity`` with the one ``directory`` was started with, writing nothing: True when
    the directory has an identity and it is the same, False when it has none yet; a different one
    stops with the way out (``repair``).

    The cached arrays of a finished section are not looked at again on a restart, so a restart
    with another selection, pool or setting would mix two things; that is a misalignment, not an
    identity-only difference. A stage's ``preflight`` calls this before any receipt exists, so a
    refused start leaves the receipt of a finished stage ``complete``."""
    path = directory / IDENTITY
    if not path.is_file():
        return False
    stored = read_json(path)
    require(
        hash_json(stored) == hash_json(identity),
        f"{directory} was made from other inputs or settings than this start brings: "
        f"{sorted(key for key in identity if stored.get(key) != identity[key])}",
        repair=repair,
    )
    return True


def bind_identity(directory: Path, identity: dict, *, repair: str) -> None:
    """Write ``identity`` on the first start of ``directory``; later starts must bring the same
    (``check_identity``)."""
    if check_identity(directory, identity, repair=repair):
        return
    products = [
        entry.name
        for entry in (directory.iterdir() if directory.is_dir() else ())
        if entry.name not in STAGE_FILES
    ]
    require(not products, f"{directory} holds {products[:3]} but no {IDENTITY}", repair=repair)
    write_json(directory / IDENTITY, identity)
