"""Lexical vocabularies shared by the caption and data-quality metrics.

* content words and the training-caption word frequencies behind every rarity measure;
* the 80 COCO object categories with a frozen synonym list (approximate CHAIR);
* gender words;
* the frozen dependency rules that turn a parsed caption into object / attribute / count / relation
  concepts, and a binary caption x term matrix in CSR form so per-method coverage is one
  ``np.bincount`` instead of a re-parse (``concept_matrix`` parses a caption population once and
  caches the matrix).

The word lists and rules are frozen; the regression test recomputes the metrics built on them
and compares them with the recorded scores.
Everything here is lexical: a mention of "dog" is not evidence that a dog is visible.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.integrity import ordered_strings_sha256
from ..utils.io import hash_json, load_npz, read_json, save_npz, write_json
from .word_lists import (
    FEMALE_WORDS,
    MALE_WORDS,
    MULTI_WORD_PHRASES,
    STOP_WORDS,
    SYNONYM_TO_CATEGORY,
)

logger = logging.getLogger(__name__)

WORD = re.compile(r"[a-z]+")
OBJECT_TOKEN = re.compile(r"[a-z_']+")


# --------------------------------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------------------------------


def words(text: str) -> list[str]:
    """Lower-case alphabetic tokens of a caption (punctuation and digits dropped)."""
    return WORD.findall(text.lower())


def is_content_word(word: str) -> bool:
    """A word that carries content: not a stop word and longer than one letter."""
    return word not in STOP_WORDS and len(word) > 1


def content_words(text: str) -> list[str]:
    """The content words of a caption (duplicates kept)."""
    return [word for word in words(text) if is_content_word(word)]


def normalized_caption(text: str) -> str:
    """The caption as space-joined lower-case words, for exact copy detection."""
    return " ".join(words(text))


@dataclass(frozen=True)
class TrainingVocabulary:
    """Document frequency of content words over the training captions.

    ``document_frequency[w]`` is the number of training captions that contain ``w`` at least once;
    ``captions`` is the number of training captions. ``normalized_captions`` (optional) holds every
    training caption in ``normalized_caption`` form, for the copy rate of model outputs.
    """

    document_frequency: dict[str, int]
    captions: int
    normalized_captions: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_texts(cls, texts: Iterable[str], *, keep_captions: bool = True) -> TrainingVocabulary:
        counter: Counter[str] = Counter()
        captions = 0
        normalized = set()
        for text in texts:
            counter.update(set(content_words(text)))
            if keep_captions:
                normalized.add(normalized_caption(text))
            captions += 1
        if captions == 0:
            raise ValueError("A training vocabulary needs at least one caption")
        return cls(dict(counter), captions, frozenset(normalized))

    def frequency(self, word: str) -> int:
        return self.document_frequency.get(word, 0)

    def surprisal(self, word: str) -> float:
        """-log of the share of training captions containing ``word`` (unseen words count once)."""
        return -math.log(self.document_frequency.get(word, 1) / self.captions)


# --------------------------------------------------------------------------------------------------
# COCO objects and gender words
# --------------------------------------------------------------------------------------------------


def object_mentions(text: str) -> list[tuple[int, int, str]]:
    """The words of a caption that name a COCO category through the synonym list (approximate
    CHAIR parsing), in reading order, as ``(start, end, category)``: the character offsets of the
    word in ``text.lower()`` (``text`` itself for lower-case or ASCII text) and the category.

    Multi-word synonyms ("hot dog") are joined first and span their words. "bat" counts as a
    baseball bat only when "baseball" occurs, and "mouse" as a computer mouse only next to
    computer/keyboard/laptop.
    """
    text = " " + text.lower() + " "
    for phrase in MULTI_WORD_PHRASES:
        text = text.replace(" " + phrase + " ", " " + phrase.replace(" ", "_") + " ")
    found = []
    for match in OBJECT_TOKEN.finditer(text):
        token = match.group()
        category = SYNONYM_TO_CATEGORY.get(token)
        if category is None:
            continue
        if token in ("bat", "bats") and "baseball" not in text:
            continue
        if token == "mouse" and not any(cue in text for cue in ("computer", "keyboard", "laptop")):
            continue
        found.append((match.start() - 1, match.end() - 1, category))  # the text was padded by one
    return found


def mentioned_objects(text: str) -> set[str]:
    """COCO categories a caption mentions, through the synonym list (``object_mentions``)."""
    return {category for _, _, category in object_mentions(text)}


def gender_mentions(text: str) -> tuple[bool, bool]:
    """(mentions a male word, mentions a female word)."""
    tokens = set(words(text))
    return bool(tokens & MALE_WORDS), bool(tokens & FEMALE_WORDS)


# --------------------------------------------------------------------------------------------------
# Dependency concepts
# --------------------------------------------------------------------------------------------------


def caption_concepts(doc: Any) -> tuple[str, ...]:
    """Frozen dependency rules: nouns, adjective/count bindings and directed relations.

    ``doc`` is a parsed caption with spaCy's token interface (``pos_``, ``lemma_``, ``is_stop``,
    ``dep_``, ``children``). Concepts are strings ``object|dog``, ``attribute|brown|dog``,
    ``count|two|dog`` and ``relation|dog|on|couch``, sorted and unique.
    """
    found = set()
    nouns = [token for token in doc if token.pos_ in {"NOUN", "PROPN"}]
    for noun in nouns:
        lemma = noun.lemma_.lower()
        if not lemma or noun.is_stop:
            continue
        found.add("object|" + lemma)
        for child in noun.children:
            if child.dep_ == "amod":
                found.add(f"attribute|{child.lemma_.lower()}|{lemma}")
            elif child.dep_ == "nummod":
                found.add(f"count|{child.lemma_.lower()}|{lemma}")
            elif child.dep_ == "prep":
                for target in child.children:
                    if target.dep_ in {"pobj", "obj"} and target.pos_ in {"NOUN", "PROPN"}:
                        found.add(
                            f"relation|{lemma}|{child.lemma_.lower()}|{target.lemma_.lower()}"
                        )
    for verb in (token for token in doc if token.pos_ == "VERB"):
        subjects = [child for child in verb.children if child.dep_ in {"nsubj", "nsubjpass"}]
        objects = [child for child in verb.children if child.dep_ in {"dobj", "obj"}]
        for subject in subjects:
            for target in objects:
                found.add(
                    f"relation|{subject.lemma_.lower()}|{verb.lemma_.lower()}|"
                    f"{target.lemma_.lower()}"
                )
    return tuple(sorted(found))


def parse_concepts(texts: Iterable[str], nlp: Any, *, batch_size: int = 256) -> Iterator[tuple]:
    """``caption_concepts`` of every text through an already loaded spaCy pipeline."""
    for doc in nlp.pipe(texts, batch_size=batch_size):
        yield caption_concepts(doc)


def concept_kind(concept: str) -> str:
    return concept.split("|", 1)[0]


# Source-frequency strata of a concept (captions mentioning it): 1, 2-5, 6-20, 21-100, >100.
FREQUENCY_STRATA = ("1", "2-5", "6-20", "21-100", ">100")
_STRATUM_UPPER_BOUNDS = np.asarray([1, 5, 20, 100])


def frequency_bins(counts: np.ndarray) -> np.ndarray:
    """Index into ``FREQUENCY_STRATA`` of every caption count (counts are at least 1)."""
    return np.searchsorted(_STRATUM_UPPER_BOUNDS, np.asarray(counts), side="left")


# --------------------------------------------------------------------------------------------------
# Caption x term incidence
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TermMatrix:
    """Binary caption x term incidence in CSR form, built once per caption population.

    Row ``r`` lists the sorted unique term ids of caption ``r`` in
    ``indices[indptr[r] : indptr[r + 1]]``. Terms are concepts (``object|dog``) or plain words;
    ``terms[id]`` is the string.
    """

    indptr: np.ndarray
    indices: np.ndarray
    terms: tuple[str, ...]

    @classmethod
    def build(cls, rows: Iterable[Iterable[str]], *, terms: Sequence[str] = ()) -> TermMatrix:
        """Index every row's terms (duplicates within a row count once); new terms are appended."""
        vocabulary = {term: index for index, term in enumerate(terms)}
        names = list(terms)
        lengths, flat = [], []
        for row in rows:
            identities = set()
            for term in row:
                index = vocabulary.get(term)
                if index is None:
                    index = vocabulary[term] = len(names)
                    names.append(term)
                identities.add(index)
            ordered = sorted(identities)
            flat.extend(ordered)
            lengths.append(len(ordered))
        indptr = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(np.asarray(lengths, dtype=np.int64), out=indptr[1:])
        return cls(indptr, np.asarray(flat, dtype=np.int32), tuple(names))

    @classmethod
    def from_words(cls, texts: Iterable[str]) -> TermMatrix:
        """Caption x content-word incidence (the vocabulary of ``TrainingVocabulary``)."""
        return cls.build(content_words(text) for text in texts)

    @property
    def rows(self) -> int:
        return len(self.indptr) - 1

    @property
    def num_terms(self) -> int:
        return len(self.terms)

    def row(self, index: int) -> list[str]:
        return [self.terms[i] for i in self.indices[self.indptr[index] : self.indptr[index + 1]]]

    def row_lengths(self) -> np.ndarray:
        return np.diff(self.indptr)

    @cached_property
    def _source_frequency(self) -> np.ndarray:
        counts = np.bincount(self.indices, minlength=self.num_terms).astype(np.int64)
        counts.flags.writeable = False
        return counts

    def document_frequency(self, caption_weights: np.ndarray | None = None) -> np.ndarray:
        """Captions containing each term, optionally weighted per caption (e.g. a retained mask).

        The unweighted count is computed once per matrix and returned read-only.
        """
        if caption_weights is None:
            return self._source_frequency
        weights = np.asarray(caption_weights)
        if weights.shape != (self.rows,):
            raise ValueError(f"Expected {self.rows} caption weights, got {weights.shape}")
        entry = np.repeat(weights, self.row_lengths())
        if weights.dtype == bool:
            return np.bincount(self.indices[entry], minlength=self.num_terms).astype(np.int64)
        return np.bincount(self.indices, weights=entry, minlength=self.num_terms)

    def save(self, path: Path) -> Path:
        return save_npz(
            path, indptr=self.indptr, indices=self.indices, terms=np.asarray(self.terms, dtype=str)
        )

    @classmethod
    def load(cls, path: Path) -> TermMatrix:
        arrays = load_npz(path)
        return cls(arrays["indptr"], arrays["indices"], tuple(arrays["terms"].tolist()))

    @cached_property
    def kinds(self) -> tuple[tuple[str, ...], np.ndarray]:
        """(sorted distinct concept kinds, kind index of every term), computed once per matrix."""
        names = [concept_kind(term) for term in self.terms]
        distinct = tuple(sorted(set(names)))
        lookup = {name: index for index, name in enumerate(distinct)}
        return distinct, np.asarray([lookup[name] for name in names], dtype=np.int64)


CONCEPT_RULES = "caption-concepts-v1"  # bump when caption_concepts changes


def concept_matrix(
    texts: Sequence[str], model_directory: Path, cache_directory: Path, *, batch_size: int = 256
) -> TermMatrix:
    """Caption x concept incidence of ``texts`` from the pinned local spaCy pipeline (NER off).

    The matrix is cached under ``cache_directory/<key>/`` where the key covers the ordered texts,
    the spaCy version, the model's ``meta.json`` and the rule version, so each caption population
    is parsed once.
    """
    import spacy

    key = hash_json(
        {
            "texts": ordered_strings_sha256(texts),
            "spacy": spacy.__version__,
            "model": read_json(model_directory / "meta.json"),
            "rules": CONCEPT_RULES,
        }
    )
    directory = cache_directory / key
    if (directory / "ready.json").is_file():
        return TermMatrix.load(directory / "concepts.npz")
    logger.info("Parsing %d captions for concepts with %s", len(texts), model_directory)
    nlp = spacy.load(model_directory, disable=["ner"])
    matrix = TermMatrix.build(parse_concepts(texts, nlp, batch_size=batch_size))
    matrix.save(directory / "concepts.npz")
    write_json(
        directory / "ready.json",
        {"captions": matrix.rows, "concepts": matrix.num_terms, "model": str(model_directory)},
    )
    return matrix
