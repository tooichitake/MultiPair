"""The per-caption arrays the ViECap captioner trains on, built once and cached by identity.

Row ``i`` is row ``i`` of the caption table of stage 01. Four arrays, all fixed-width and padded
with -1 so that a batch is a row gather:

* ``caption_ids``    int32 [N, T]  GPT-2 ids of the normalised caption
* ``caption_length`` int16 [N]     valid ids of the row
* ``entity_ids``     int32 [N, E]  indices into the entity table of the caption's entities, in order
* ``entity_count``   int8  [N]     valid entries of the row

The entities of a caption are what the release's training filter leaves of its first ``E`` noun
lemmas (``data.viecap_entities``: person words become ``person``, the other nouns stay when
they are Visual Genome objects and no stop word); they are in caption order at the first
occurrence of each lemma (the release's order is the hash order of a ``set``), and ``person``
may be listed several times, because each entry is dropped or kept on its own at a training step.
The entity table lists the names the entity ids index, with the GPT-2 ids of each name written as
``" " + name`` (``entity_piece_ids`` int32 [V, P], padded with -1); it is built from the captions:
the distinct entities by descending number of captions, then alphabetically.

The caption target is the caption as the release writes it (``normalise_caption``: capitalised,
a final period when it ends in no punctuation mark), encoded without a leading space or an end
token (``CaptionsDataset.py``); ``T`` is the release's rule for the longest
caption, ``min(int(mean + 10 * std), max)`` of the token lengths of the caption table, and a longer
caption is cut to ``T`` ids. The cache lives in
``<cache_directory>/<identity>/``; its ``record.json`` is written last and carries the
statistics of the arrays. The noun lemmas of the tagger are cached beside it
(``noun-lemmas-<key>.json``), so that a change of the widths does not parse again.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config.viecap import ViecapConfig
from ..utils.integrity import ordered_strings_sha256, require
from ..utils.io import (
    hash_json,
    read_json,
    read_jsonl,
    save_npy,
    write_json,
)
from .viecap_entities import lemma_table, release_entities
from .viecap_nouns import cached_noun_lemmas, tagger_identity
from .viecap_text import PromptPieces, TextTokenizer, normalise_caption

logger = logging.getLogger(__name__)

ARRAYS_RULES = "viecap-arrays-v5"  # bump when the extraction, the filter or the target changes
PADDING = -1
ARRAY_NAMES = ("caption_ids", "caption_length", "entity_ids", "entity_count", "entity_piece_ids")
TOP_COUNT = 50  # most frequent entries listed in the record


@dataclass(frozen=True)
class ViecapArrays:
    """The arrays of one identity (see the module docstring for shapes and dtypes)."""

    caption_ids: np.ndarray  # int32 [N, T]
    caption_length: np.ndarray  # int16 [N]
    entity_ids: np.ndarray  # int32 [N, E]
    entity_count: np.ndarray  # int8 [N]
    entity_table: tuple[str, ...]  # V names; entity_ids index into it
    entity_piece_ids: np.ndarray  # int32 [V, P] GPT-2 ids of " " + name, padded with -1
    identity: str
    directory: Path
    record: dict[str, Any]

    def __len__(self) -> int:
        return len(self.caption_length)

    def prompt_pieces(self, tokenizer: TextTokenizer) -> PromptPieces:
        """The hard-prompt pieces of the entity table (the name pieces come from the cache)."""
        rows = [[int(i) for i in row if i != PADDING] for row in self.entity_piece_ids]
        return PromptPieces.from_entity_pieces(tokenizer, rows)


def arrays_identity(
    texts_sha256: str,
    tagger: dict[str, Any],
    tokenizer: TextTokenizer,
    config: ViecapConfig,
    objects_sha256: str,
) -> str:
    """The hash of everything the arrays are a function of.

    ``tagger`` is the identity of the noun tagger (``data.viecap_nouns.tagger_identity``), kept
    under the key ``parser``. The entity table is a function of the texts, the tagger and the
    filter vocabulary, which the key already holds.
    """
    return hash_json(
        {
            "rules": ARRAYS_RULES,
            "texts": texts_sha256,
            "tokenizer": tokenizer.identity,
            "parser": tagger,  # the key keeps the name of the cache identity: it is the tagger
            "objects": objects_sha256,
            "max_entities": config.max_entities,
        }
    )


def caption_token_limit(lengths: Sequence[int]) -> int:
    """The release's longest training caption (``CaptionsDataset.py``): ``min(int(mean + 10 * std),
    max)`` of the token lengths, in float32 with the unbiased standard deviation of torch."""
    values = torch.tensor(list(lengths), dtype=torch.float32)
    spread = values.std() if len(values) > 1 else torch.zeros(())
    return min(int(values.mean() + 10 * spread), int(values.max()))


def encode_captions(
    texts: Sequence[str], tokenizer: TextTokenizer
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """``caption_ids`` [N, T], ``caption_length`` [N] and the statistics of the token lengths.

    Every caption is normalised (``normalise_caption``) and encoded (no space or end token); ``T``
    is ``caption_token_limit`` of the lengths and a longer caption is cut to ``T`` ids.
    """
    tokens = tokenizer.encode([normalise_caption(text) for text in texts])
    lengths = np.asarray([len(row) for row in tokens])
    require(
        len(tokens) > 0 and lengths.min() > 0,
        "A caption has no token",
        repair="Check the caption table of stage 01",
    )
    limit = caption_token_limit(lengths.tolist())
    ids = np.full((len(texts), limit), PADDING, dtype=np.int32)
    for row, kept in enumerate(tokens):
        kept = kept[:limit]
        ids[row, : len(kept)] = kept
    statistics = {
        "max_caption_tokens": limit,
        "caption_tokens_mean": float(lengths.mean()),
        "caption_tokens_std": float(lengths.std(ddof=1)) if len(lengths) > 1 else 0.0,
        "caption_tokens_max": int(lengths.max()),
        "share_caption_cut": float((lengths > limit).mean()),
    }
    return ids, np.minimum(lengths, limit).astype(np.int16), statistics


def pack_entities(
    filtered: Sequence[Sequence[int]], max_entities: int
) -> tuple[np.ndarray, np.ndarray]:
    """``entity_ids`` [N, max_entities] and ``entity_count`` [N]."""
    ids = np.full((len(filtered), max_entities), PADDING, dtype=np.int32)
    count = np.zeros(len(filtered), dtype=np.int8)
    for row, entities in enumerate(filtered):
        require(
            len(entities) <= max_entities,
            f"Caption {row} has {len(entities)} entities, more than the {max_entities} of a row",
            repair="Filter with release_entities(..., max_entities=...)",
        )
        ids[row, : len(entities)] = entities
        count[row] = len(entities)
    return ids, count


def table_pieces(table: Sequence[str], tokenizer: TextTokenizer) -> np.ndarray:
    """``entity_piece_ids`` [V, P]: the GPT-2 ids of ``" " + name``, padded with -1."""
    pieces = tokenizer.encode([f" {name}" for name in table])
    ids = np.full((len(table), max(map(len, pieces), default=1)), PADDING, dtype=np.int32)
    for row, piece in enumerate(pieces):
        ids[row, : len(piece)] = piece
    return ids


def load_arrays(directory: Path, identity: str) -> ViecapArrays:
    """The cached arrays of ``directory`` (their shapes are checked against the record)."""
    record = read_json(directory / "record.json")
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in ARRAY_NAMES}
    table = tuple(read_json(directory / "entity_table.json"))
    per_caption = ARRAY_NAMES[:4]
    require(
        all(len(arrays[name]) == record["num_captions"] for name in per_caption)
        and len(table) == len(arrays["entity_piece_ids"])
        and ordered_strings_sha256(table) == record["entity_table_sha256"],
        f"The arrays of {directory} do not match its record",
        repair=f"Delete {directory} to build them again",
    )
    return ViecapArrays(
        **arrays, entity_table=table, identity=identity, directory=directory, record=record
    )


def build_viecap_arrays(
    captions_jsonl: Path | str,
    nlp: Any,
    tokenizer: TextTokenizer,
    config: ViecapConfig,
    *,
    objects: Sequence[str],
    cache_directory: Path | str,
    batch_size: int = 1000,
    n_process: int = 1,
) -> ViecapArrays:
    """The arrays of the captions of ``captions_jsonl`` (field ``text``), from the cache when its
    identity matches, otherwise parsed, filtered, tokenized and written. ``objects`` are the
    single-word Visual Genome objects of the release (``data.viecap_vocabulary``).

    ``nlp`` is the loaded spaCy pipeline (``data.viecap_nouns.load_tagger``); ``batch_size`` and
    ``n_process`` only decide how fast it runs, the arrays do not depend on them.
    """
    texts = [str(record["text"]) for record in read_jsonl(captions_jsonl)]
    require(len(texts) > 0, f"{captions_jsonl} has no caption", repair="Run stage 01")
    texts_sha256, tagger = ordered_strings_sha256(texts), tagger_identity(nlp)
    identity = arrays_identity(
        texts_sha256, tagger, tokenizer, config, ordered_strings_sha256(objects)
    )
    directory = Path(cache_directory) / identity
    if (directory / "record.json").is_file():
        logger.info("ViECap arrays %s found in %s", identity[:12], directory)
        return load_arrays(directory, identity)

    seconds: dict[str, float] = {}
    lemmas, parse_seconds = cached_noun_lemmas(
        texts,
        texts_sha256,
        nlp,
        Path(cache_directory),
        batch_size=batch_size,
        n_process=n_process,
    )
    clock = time.perf_counter()
    vocabulary = frozenset(objects)
    entities = [
        release_entities(entry, vocabulary, max_entities=config.max_entities) for entry in lemmas
    ]
    table, filtered = lemma_table(entities)
    entity_ids, entity_count = pack_entities(filtered, config.max_entities)
    piece_ids = table_pieces(table, tokenizer)
    seconds["filter"], clock = time.perf_counter() - clock, time.perf_counter()
    caption_ids, caption_length, caption_statistics = encode_captions(texts, tokenizer)
    seconds["tokenize"] = time.perf_counter() - clock
    if parse_seconds is not None:
        seconds["parse"] = parse_seconds

    record = arrays_record(
        identity, lemmas, filtered, table, caption_statistics, seconds, config, tagger
    )
    write_json(directory / "entity_table.json", list(table))
    per_array = (caption_ids, caption_length, entity_ids, entity_count, piece_ids)
    for name, array in zip(ARRAY_NAMES, per_array, strict=True):
        save_npy(directory / f"{name}.npy", array)
    write_json(directory / "record.json", record)
    logger.info("ViECap arrays %s written to %s", identity[:12], directory)
    return load_arrays(directory, identity)


def arrays_record(
    identity: str,
    lemmas: Sequence[Sequence[str]],
    filtered: Sequence[Sequence[int]],
    table: Sequence[str],
    caption_statistics: dict[str, float],
    seconds: dict[str, float],
    config: ViecapConfig,
    tagger: dict[str, Any],
) -> dict[str, Any]:
    """The statistics and the inputs of one build (the content of ``record.json``): ``lemmas`` are
    the distinct noun lemmas of every caption, ``filtered`` its entities after the release's
    filter, as table indices; ``caption_statistics`` are those of ``encode_captions``."""
    num_captions = len(lemmas)
    nouns = np.asarray([len(entry) for entry in lemmas])
    counts = np.asarray([len(entry) for entry in filtered])
    used = Counter(index for entry in filtered for index in entry)
    return {
        "identity": identity,
        "rules": ARRAYS_RULES,
        "num_captions": num_captions,
        **caption_statistics,
        "max_entities": config.max_entities,
        "entity_order": "caption order, first occurrence of each lemma",
        "parser": tagger,
        "entity_table_size": len(table),
        "entity_table_sha256": ordered_strings_sha256(table),
        "mean_nouns": float(nouns.mean()),
        "share_nouns_cut": float((nouns > config.max_entities).mean()),
        "mean_entities": float(counts.mean()),
        "share_without_entity": float((counts == 0).mean()),
        "distinct_entries_used": len(used),
        "top_entities": [[table[index], count] for index, count in used.most_common(TOP_COUNT)],
        "seconds": seconds,
    }
