"""The noun tagger behind the ViECap entities: the pinned spaCy pipeline and its noun lemmas.

ViECap builds the hard prompt of a training caption from the caption's own nouns (paper section
4.1). The nouns are the tokens tagged ``NN`` or ``NNS``, as lower-case lemmas in caption order,
each lemma once at its first occurrence, one lemma per noun token (adjacent nouns are not merged;
this is the entity list of the release before its filter, ``data.viecap_entities``). The pipeline
without the parser and the entity recogniser tags and lemmatizes; its identity (the spaCy version
and the language, name and version of the model) keys the cache of the lemma lists and the arrays,
so that another tagger version builds its own copy.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..utils.integrity import require
from ..utils.io import atomic_write, hash_json, json_dumps

logger = logging.getLogger(__name__)

LEMMAS_RULES = "viecap-noun-lemmas-v1"  # bump when the lemma lists of a tagger change meaning
NOUN_TAGS = frozenset({"NN", "NNS"})  # Penn tags of common nouns, singular and plural
EXCLUDED_COMPONENTS = ("parser", "ner")  # the tagger and the lemmatizer need neither
LOG_EVERY = 50_000  # captions between two progress lines


def load_tagger(model_directory: Path | str) -> Any:
    """The pinned spaCy pipeline without the parser and the entity recogniser."""
    import spacy

    return spacy.load(Path(model_directory), exclude=list(EXCLUDED_COMPONENTS))


def library_version(name: str) -> str:
    """The installed version of a package, empty when it is not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def tagger_identity(nlp: Any) -> dict[str, Any]:
    """Name and version of everything that decides the lemmas (JSON-serializable)."""
    meta = getattr(nlp, "meta", {})
    return {
        "name": "spacy",
        "version": library_version("spacy"),
        "model": [meta.get(key) for key in ("lang", "name", "version")],
    }


def clean_lemma(lemma: str) -> str:
    """A lemma as the prompt writes it: lower case, no white space inside."""
    return "_".join(lemma.lower().split())


def noun_lemmas(doc: Iterable[Any]) -> tuple[str, ...]:
    """The distinct noun lemmas of a parsed caption (tokens with ``tag_`` and ``lemma_``), caption
    order, first occurrence kept. A token whose lemma is empty is not a noun here."""
    lemmas = (clean_lemma(token.lemma_) for token in doc if token.tag_ in NOUN_TAGS)
    return tuple(dict.fromkeys(lemma for lemma in lemmas if lemma))


def tag_captions(
    texts: Iterable[str], nlp: Any, *, batch_size: int = 1000, n_process: int = 1
) -> list[tuple[str, ...]]:
    """The noun lemmas of every caption (one tuple per caption, caption order, unfiltered).

    ``nlp`` is a loaded spaCy pipeline; ``n_process`` above 1 parses on that many processes and
    keeps the caption order.
    """
    result: list[tuple[str, ...]] = []
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        result.append(noun_lemmas(doc))
        if len(result) % LOG_EVERY == 0:
            logger.info("Parsed %d captions", len(result))
    return result


def cached_noun_lemmas(
    texts: Sequence[str],
    texts_sha256: str,
    nlp: Any,
    cache_directory: Path,
    **options: int,
) -> tuple[list[tuple[str, ...]], float | None]:
    """The noun lemmas of the captions and the seconds the parse took (None when read from the
    cache ``noun-lemmas-<key>.json``, keyed by the captions and the tagger)."""
    key = hash_json({"rules": LEMMAS_RULES, "texts": texts_sha256, "tagger": tagger_identity(nlp)})
    path = cache_directory / f"noun-lemmas-{key}.json"
    if path.is_file():
        lemmas = [tuple(entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
        require(
            len(lemmas) == len(texts),
            f"{path} does not match the caption table",
            repair=f"Delete {path} to parse again",
        )
        return lemmas, None
    clock = time.perf_counter()
    lemmas = tag_captions(texts, nlp, **options)
    seconds = time.perf_counter() - clock
    atomic_write(path, json_dumps([list(entry) for entry in lemmas], indent=None).encode("utf-8"))
    return lemmas, seconds
