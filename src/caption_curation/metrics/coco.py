"""Official COCO caption metrics: BLEU-1..4, METEOR, ROUGE-L, CIDEr and SPICE from pycocoevalcap.

Captions and references are tokenized by the Stanford PTB tokenizer (Java, ``-preserveLines
-lowerCase``, punctuation removed) exactly as in the COCO caption evaluation server. CIDEr uses the
document frequency of the reference corpus being scored (``CiderScorer.compute_doc_freq``), so a
subset scored on its own gets a different CIDEr than the same images inside the full split; use
the per-image CIDEr of the full split for subset means.

Reference tokens are cached on disk (``cache_directory/<key>/``) because the Java tokenizer is the
slow part of a CIDEr-only decode of a window; hypotheses are always tokenized afresh. There is no
Python fallback for any metric: missing Java, missing SPICE jars or a non-finite score stop the run.
"""

from __future__ import annotations

import logging
import math
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.env import ensure_java_on_path, ptb_tokenizer_jar
from ..utils.integrity import fingerprint, require, warn_if_differs
from ..utils.io import (
    ShardedRecordWriter,
    hash_json,
    load_npz,
    read_json,
    read_jsonl,
    save_npz,
    shard_paths,
    write_json,
    write_jsonl,
)

logger = logging.getLogger(__name__)

METRICS = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")
BLEU_METRICS = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4")
# SPICE reports these tuple categories ("Cardinality" is the count category).
SPICE_CATEGORIES = ("All", "Object", "Attribute", "Relation", "Color", "Cardinality", "Size")
SPICE_FIELDS = ("pr", "re", "f", "tp", "fp", "fn", "numImages")
SPICE_JARS = ("stanford-corenlp-3.6.0.jar", "stanford-corenlp-3.6.0-models.jar")
CACHE_SCHEMA = "ptb-reference-tokens-v2"
CIDER_N, CIDER_SIGMA = 4, 6.0


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------


@dataclass
class CaptionScores:
    """Corpus and per-image scores of one set of predictions (native scale, 0-1 except CIDEr).

    ``per_image[metric]`` is a float64 array aligned with ``image_ids``. For BLEU the per-image
    values are pycocoevalcap's sentence BLEU, and the corpus BLEU is not their mean (it pools n-gram
    counts); the same holds for METEOR. ``spice_details[category][field]`` holds SPICE's per-image
    precision ``pr``, recall ``re``, F-score ``f`` and the tuple counts ``tp``/``fp``/``fn``;
    undefined values (a category with no tuples) are NaN, never zero.
    """

    image_ids: list[str]
    corpus: dict[str, float]
    per_image: dict[str, np.ndarray]
    spice_details: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    reference_cache: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.image_ids)

    def points(self) -> dict[str, float]:
        """Corpus scores x 100, the scale papers report."""
        return {name: 100.0 * value for name, value in self.corpus.items()}

    def spice_micro(self) -> dict[str, dict[str, float]]:
        """Micro precision/recall/F1 of every SPICE category from the summed tuple counts."""
        return spice_micro(self.spice_details)

    def arrays(self) -> dict[str, np.ndarray]:
        """Flat numeric columns for ``save_npz`` (``spice_<Category>_<field>`` for the details)."""
        columns = dict(self.per_image.items())
        for category, fields in self.spice_details.items():
            for name, values in fields.items():
                columns[f"spice_{category}_{name}"] = values
        return columns

    def records(self) -> Iterator[dict[str, Any]]:
        """One JSON-ready row per image (NaN written as null) for ``ShardedRecordWriter``."""
        for row, image_id in enumerate(self.image_ids):
            record: dict[str, Any] = {"image_id": image_id}
            for name, values in self.per_image.items():
                record[name] = _finite_or_none(values[row])
            if self.spice_details:
                record["SPICE_details"] = {
                    category: {
                        name: _finite_or_none(values[row]) for name, values in fields.items()
                    }
                    for category, fields in self.spice_details.items()
                }
            yield record

    def save(self, directory: Path | str) -> Path:
        """Write ``corpus.json``, ``per_image.npz`` and the per-image rows as sharded JSONL.

        The directory must not hold saved scores yet (shards are append-only).
        """
        directory = Path(directory)
        if (directory / "corpus.json").exists() or shard_paths(directory / "images"):
            raise FileExistsError(f"{directory} already holds saved caption scores")
        with ShardedRecordWriter(directory / "images", rows_per_shard=8192) as writer:
            writer.extend(self.records())
        save_npz(directory / "per_image.npz", **self.arrays())
        # corpus.json is written last and marks a complete save.
        write_json(
            directory / "corpus.json",
            {
                "images": len(self.image_ids),
                "corpus": self.corpus,
                "points": self.points(),
                "metrics": list(self.per_image),
                "spice_categories": list(self.spice_details),
                "reference_cache": self.reference_cache,
                "image_ids": list(self.image_ids),
            },
        )
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> CaptionScores:
        """Read scores written by ``save``: numbers from the NPZ, image IDs from ``corpus.json``."""
        directory = Path(directory)
        saved = read_json(directory / "corpus.json")
        image_ids = saved["image_ids"]
        arrays = load_npz(directory / "per_image.npz")
        require(
            len(image_ids) == saved["images"]
            and all(len(values) == len(image_ids) for values in arrays.values()),
            f"Saved caption scores in {directory} are incomplete or misaligned",
            repair="Score the predictions again into an empty directory",
        )
        per_image = {name: arrays[name] for name in saved["metrics"]}
        details: dict[str, dict[str, np.ndarray]] = {}
        for category in saved["spice_categories"]:
            prefix = f"spice_{category}_"
            details[category] = {
                name[len(prefix) :]: values
                for name, values in arrays.items()
                if name.startswith(prefix)
            }
        return cls(image_ids, dict(saved["corpus"]), per_image, details, saved["reference_cache"])


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def spice_micro(details: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    """Pool SPICE tuple counts over images: precision = tp/(tp+fp), recall = tp/(tp+fn), F1.

    An undefined ratio (no predicted or no reference tuples of a category) is reported as 0.0.
    """
    result = {}
    for category, fields in details.items():
        tp, fp, fn = (float(np.nansum(fields[name])) for name in ("tp", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[category] = {"precision": precision, "recall": recall, "f1": f1}
    return result


# --------------------------------------------------------------------------------------------------
# Reference corpus (PTB tokens and CIDEr document frequency)
# --------------------------------------------------------------------------------------------------


@dataclass
class ReferenceCorpus:
    """PTB-tokenized references of one evaluation split and the official CIDEr document frequency.

    Prepare it once per split and pass it to ``score_captions`` for every method scored on it.
    """

    image_ids: list[str]
    tokens: dict[str, list[str]]
    document_frequency: dict[tuple[str, ...], float]
    key: str
    cache: dict[str, Any] = field(default_factory=dict)

    def matches(self, references: Mapping[str, Sequence[str]]) -> bool:
        return self.key == reference_key(references)


def reference_key(references: Mapping[str, Sequence[str]]) -> str:
    """Identity of a reference set: independent of dictionary order, sensitive to every text."""
    return hash_json(
        {
            "schema": CACHE_SCHEMA,
            "pycocoevalcap": _package_version(),
            "references": {key: list(texts) for key, texts in references.items()},
        }
    )


def prepare_references(
    references: Mapping[str, Sequence[str]], *, cache_directory: Path | str | None = None
) -> ReferenceCorpus:
    """PTB-tokenize references (or read them from the cache) and compute the CIDEr DF."""
    _validate_references(references)
    ids = list(references)
    key = reference_key(references)
    tokens = None
    cache: dict[str, Any] = {"enabled": cache_directory is not None, "key": key, "reused": False}
    if cache_directory is not None:
        directory = Path(cache_directory) / key
        cache["path"] = str(directory)
        tokens = _read_reference_cache(directory, references)
        cache["reused"] = tokens is not None
    if tokens is None:
        tokens = ptb_tokenize({identity: list(references[identity]) for identity in ids})
        if cache_directory is not None:
            _write_reference_cache(Path(cache_directory) / key, ids, tokens)
    for identity in ids:
        require(
            len(tokens[identity]) == len(references[identity]),
            f"PTB tokenization lost references of {identity}",
            repair="Delete the reference cache directory and score again",
        )
    return ReferenceCorpus(ids, tokens, cider_document_frequency(tokens, ids), key, cache)


def cider_document_frequency(
    tokens: Mapping[str, Sequence[str]], ids: Sequence[str] | None = None
) -> dict[tuple[str, ...], float]:
    """The exact ``CiderScorer.compute_doc_freq`` of a tokenized reference corpus."""
    from pycocoevalcap.cider.cider_scorer import CiderScorer

    scorer = CiderScorer(n=CIDER_N, sigma=CIDER_SIGMA)
    for identity in ids if ids is not None else list(tokens):
        scorer += (None, list(tokens[identity]))
    scorer.compute_doc_freq()
    return dict(scorer.document_frequency)


def _validate_references(references: Mapping[str, Sequence[str]]) -> None:
    if len(references) < 2:
        raise ValueError("CIDEr document frequency needs at least two reference images")
    for identity, texts in references.items():
        if not isinstance(identity, str):
            raise TypeError(f"Image IDs must be strings, got {identity!r}")
        if isinstance(texts, str) or not texts:
            raise ValueError(f"Image {identity} needs a non-empty list of reference captions")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(f"Image {identity} has an empty or non-string reference caption")


def _package_version() -> str:
    try:
        return metadata.version("pycocoevalcap")
    except metadata.PackageNotFoundError:
        return "missing"


def _read_reference_cache(
    directory: Path, references: Mapping[str, Sequence[str]]
) -> dict[str, list[str]] | None:
    marker = directory / "cache.json"
    if not marker.is_file():
        return None
    saved = read_json(marker)
    warn_if_differs(
        "ptb_tokenizer_jar",
        saved.get("tokenizer_jar"),
        fingerprint(ptb_tokenizer_jar()),
        message="The PTB tokenizer jar changed since the reference tokens were cached",
        cache=str(directory),
    )
    tokens = {row["image_id"]: row["tokens"] for row in read_jsonl(directory / "references.jsonl")}
    require(
        len(tokens) == saved["images"] == len(references) and tokens.keys() == set(references),
        f"Reference token cache {directory} does not cover the references it is keyed by",
        repair=f"Delete {directory} and score again",
    )
    return tokens


def _write_reference_cache(directory: Path, ids: Sequence[str], tokens: Mapping) -> None:
    write_jsonl(
        directory / "references.jsonl",
        ({"image_id": identity, "tokens": tokens[identity]} for identity in ids),
    )
    # The marker is written last: a directory without it is an interrupted write and is redone.
    write_json(
        directory / "cache.json",
        {
            "schema": CACHE_SCHEMA,
            "images": len(ids),
            "pycocoevalcap": _package_version(),
            "tokenizer_jar": fingerprint(ptb_tokenizer_jar()),
            "tokenization": "Stanford PTBTokenizer -preserveLines -lowerCase, punctuation removed",
        },
    )


# --------------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------------


def ptb_tokenize(captions: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Official PTB tokenization of ``{image_id: [caption, ...]}`` (one Java call)."""
    ensure_java_on_path()
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    tokenized = PTBTokenizer().tokenize(
        {key: [{"caption": text} for text in texts] for key, texts in captions.items()}
    )
    for key, texts in captions.items():
        require(
            len(tokenized.get(key, ())) == len(texts),
            f"The PTB tokenizer returned {len(tokenized.get(key, ()))} lines for {key}, "
            f"expected {len(texts)}",
            repair="Check that no caption contains a raw line break the tokenizer splits on",
        )
    return tokenized


def score_captions(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    metrics: Sequence[str] = METRICS,
    cache_directory: Path | str | None = None,
    corpus: ReferenceCorpus | None = None,
) -> CaptionScores:
    """Score one predicted caption per image with the official COCO metrics.

    ``predictions`` and ``references`` must cover the same image IDs; the per-image arrays follow
    the order of ``predictions``. ``corpus`` (from ``prepare_references`` on the same references)
    skips the reference tokenization; otherwise it is read from or written to ``cache_directory``.
    """
    selected = tuple(dict.fromkeys(metrics))
    unknown = set(selected) - set(METRICS)
    if not selected or unknown:
        raise ValueError(
            f"Unknown or empty metric selection {sorted(unknown)}; choose from {METRICS}"
        )
    ids = list(predictions)
    if set(ids) != set(references):
        raise ValueError("Predictions must cover the reference image IDs exactly once")
    for identity, text in predictions.items():
        if not isinstance(text, str):
            raise ValueError(f"Prediction of {identity} is not a string")
    if corpus is None:
        corpus = prepare_references(references, cache_directory=cache_directory)
    elif not corpus.matches(references):
        raise ValueError("The prepared reference corpus belongs to other references")
    ground_truth = {identity: corpus.tokens[identity] for identity in ids}
    hypotheses = ptb_tokenize({identity: [predictions[identity]] for identity in ids})

    corpus_scores: dict[str, float] = {}
    per_image: dict[str, np.ndarray] = {}
    details: dict[str, dict[str, np.ndarray]] = {}
    if set(selected) & set(BLEU_METRICS):
        _score_bleu(ground_truth, hypotheses, selected, corpus_scores, per_image)
    if "METEOR" in selected:
        corpus_scores["METEOR"], per_image["METEOR"] = _score_meteor(ground_truth, hypotheses)
    if "ROUGE_L" in selected:
        from pycocoevalcap.rouge.rouge import Rouge

        score, scores = Rouge().compute_score(ground_truth, hypotheses)
        corpus_scores["ROUGE_L"], per_image["ROUGE_L"] = float(score), np.asarray(scores, float)
    if "CIDEr" in selected:
        corpus_scores["CIDEr"], per_image["CIDEr"] = _score_cider(
            ground_truth, hypotheses, corpus.document_frequency
        )
    if "SPICE" in selected:
        corpus_scores["SPICE"], per_image["SPICE"], details = _score_spice(ground_truth, hypotheses)

    ordered = {name: corpus_scores[name] for name in selected}
    for name, value in ordered.items():
        values = per_image[name]
        if not math.isfinite(value) or len(values) != len(ids) or not np.isfinite(values).all():
            raise FloatingPointError(f"{name} did not return complete finite scores")
    return CaptionScores(
        ids, ordered, {name: per_image[name] for name in selected}, details, corpus.cache
    )


def _score_bleu(ground_truth, hypotheses, selected, corpus_scores, per_image) -> None:
    from pycocoevalcap.bleu.bleu import Bleu

    scores, individual = Bleu(4).compute_score(ground_truth, hypotheses, verbose=0)
    for name, score, values in zip(BLEU_METRICS, scores, individual, strict=True):
        if name in selected:
            corpus_scores[name] = float(score)
            per_image[name] = np.asarray(values, dtype=np.float64)


def _score_meteor(ground_truth, hypotheses) -> tuple[float, np.ndarray]:
    from pycocoevalcap.meteor.meteor import Meteor

    scorer = Meteor()
    try:
        score, scores = scorer.compute_score(ground_truth, hypotheses)
    finally:
        # Stop the Java process now and leave the lock free, so the scorer's __del__ cannot hang.
        process = scorer.meteor_p
        process.kill()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            logger.warning("METEOR process %s did not exit after kill", process.pid)
        if scorer.lock.locked():
            scorer.lock.release()
    return float(score), np.asarray(scores, dtype=np.float64)


def _score_cider(ground_truth, hypotheses, document_frequency) -> tuple[float, np.ndarray]:
    """The unchanged official CIDEr-D math with the reference corpus' document frequency."""
    from pycocoevalcap.cider.cider_scorer import CiderScorer

    scorer = CiderScorer(n=CIDER_N, sigma=CIDER_SIGMA)
    for identity in ground_truth:
        scorer += (hypotheses[identity][0], ground_truth[identity])
    scorer.document_frequency = defaultdict(float, document_frequency)
    require(
        len(scorer.ctest) >= max(scorer.document_frequency.values()),
        "The CIDEr document frequency counts more images than are being scored",
        repair="Prepare the reference corpus from exactly the references being scored",
    )
    scores = np.asarray(scorer.compute_cider(), dtype=np.float64)
    return float(np.mean(scores)), scores


def spice_directory() -> Path:
    """The pycocoevalcap SPICE directory (its CoreNLP jars belong in ``lib/``)."""
    spec = find_spec("pycocoevalcap.spice.spice")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("pycocoevalcap is required for SPICE")
    return Path(spec.origin).parent


def check_java8(java: str) -> None:
    """Raise unless ``java`` is a Java 8 runtime (SPICE 1.0 needs its JavaScript engine)."""
    observed = subprocess.run([java, "-version"], capture_output=True, text=True, check=True)
    if 'version "1.8.' not in observed.stderr + observed.stdout:
        raise RuntimeError(
            "SPICE 1.0 needs Java 8 (its JavaScript engine is missing from later JDKs); "
            f"found: {(observed.stderr + observed.stdout).strip().splitlines()[:1]}"
        )


@lru_cache(maxsize=1)
def spice_ready() -> Path:
    """The pycocoevalcap SPICE directory, after checking Java 8 and both CoreNLP 3.6.0 jars.

    pycocoevalcap's ``Spice()`` downloads the CoreNLP archive when a jar is missing; this check runs
    first so evaluation never reaches the network. A passed check is kept for the process.
    """
    java = ensure_java_on_path()
    directory = spice_directory()
    for name in SPICE_JARS:
        if not (directory / "lib" / name).is_file():
            raise FileNotFoundError(
                f"SPICE needs {directory / 'lib' / name}; install the metric assets with "
                "tools/prepare_resources.py (evaluation never downloads them)"
            )
    check_java8(java)
    return directory


def _score_spice(ground_truth, hypotheses) -> tuple[float, np.ndarray, dict]:
    spice_ready()
    from pycocoevalcap.spice.spice import Spice

    score, scores = Spice().compute_score(ground_truth, hypotheses)
    # Spice sorts the image IDs; map its rows back to our order.
    order = {identity: row for row, identity in enumerate(sorted(ground_truth))}
    rows = [scores[order[identity]] for identity in ground_truth]
    categories = [name for name in SPICE_CATEGORIES if name in rows[0]]
    categories += sorted(set(rows[0]) - set(SPICE_CATEGORIES))
    details = {}
    for category in categories:
        names = [name for name in SPICE_FIELDS if name in rows[0][category]]
        names += sorted(set(rows[0][category]) - set(SPICE_FIELDS))
        details[category] = {
            name: np.asarray([row[category][name] for row in rows], dtype=np.float64)
            for name in names
        }
    return float(score), details["All"]["f"].copy(), details
