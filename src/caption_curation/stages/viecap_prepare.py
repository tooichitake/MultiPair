"""What the ViECap captioner makes once before its first fit: the GPT-2 tokenizer, the
per-caption arrays and the entity banks.

* The arrays (``data.viecap_arrays``): the GPT-2 ids of every caption target and the entities of
  every caption (its nouns after the release's training filter), cached under
  ``data/interim/viecap/<identity>/`` and found again by their identity, so that the three seeds of
  an arm, the three arms of a profile and the fits of a resume read the one copy. ``n_process``
  is 1: the tagger runs in the one process that prepares.
* The entity banks (``retrieval.entity_bank``): the CLIP text embeddings of every vocabulary a
  decode retrieves from, one per class name (the prompt ensemble), cached
  under ``data/interim/viecap/banks/<key>/`` by the vocabulary file, the template set and the CLIP
  encoder. A bank is made once and then only read: every window decode of every fit
  uses the same numbers, whatever the GPU would compute again. The text encoder is opened only when
  a bank is missing and released at once.

``prepare`` is called by the stage before its fits start and by every child (cache hits); it never
trains. The decoder of a window (``Preparation.decoder``) holds the banks of the vocabularies of
the profile's retrieval entries (``[viecap.retrieval]``) and the GPT-2 tokenizer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config.viecap import ViecapConfig, ViecapModelConfig
from ..context import RunContext
from ..data.viecap_arrays import ViecapArrays, build_viecap_arrays
from ..data.viecap_nouns import load_tagger
from ..data.viecap_text import Gpt2Tokenizer, PromptPieces
from ..data.viecap_vocabulary import PROMPT_TEMPLATES, load_vocabulary, vocabulary_path
from ..encoders.cache import snapshot_path
from ..retrieval.entity_bank import TextEncoder, build_entity_bank
from ..training.viecap_decoder import EntityVocabulary, ViecapDecoder
from ..utils.integrity import ordered_strings_sha256, require, sha256_file
from ..utils.io import hash_json, read_json, save_npy, write_json
from . import layout

logger = logging.getLogger(__name__)

VIECAP_CACHE = "data/interim/viecap"  # <identity>/ (arrays), banks/<key>/ (entity banks)
BANKS = "banks"
BANK_RULES = "viecap-bank-v1"  # bump when the bank construction changes meaning
RECORD_OMITS = ("top_entities",)  # a list too long for a stage summary


@dataclass(frozen=True)
class Bank:
    """One entity bank: the class names, their unit-norm CLIP text rows, where they are cached."""

    name: str  # the vocabulary: "coco80", "vgoi", "openimages"
    names: tuple[str, ...]
    embeddings: np.ndarray  # float32 [V, 512]
    key: str
    directory: Path
    cached: bool  # read from the cache, not made by this call
    seconds: float  # of the build (as recorded when the bank was made)

    def record(self) -> dict:
        return {
            "vocabulary": self.name,
            "classes": len(self.names),
            "key": self.key,
            "directory": self.directory.as_posix(),
            "cached": self.cached,
            "build_seconds": self.seconds,
        }


@dataclass(frozen=True)
class Preparation:
    """What ``prepare`` made or found: the tokenizer, the arrays and the entity banks."""

    tokenizer: Gpt2Tokenizer
    arrays: ViecapArrays
    banks: dict[str, Bank]
    gpt2: Path
    seconds: float

    def decoder(self, model: ViecapModelConfig, device: str) -> ViecapDecoder:
        """The decoder of the windows of models of configuration ``model`` on ``device``: the banks
        with the hard-prompt pieces of their names (the template of training) and the tokenizer's
        text decoder and stop tokens."""
        return ViecapDecoder.build(
            {
                name: EntityVocabulary(
                    torch.from_numpy(bank.embeddings),
                    PromptPieces.build(self.tokenizer, bank.names),
                )
                for name, bank in self.banks.items()
            },
            self.tokenizer.decode,
            self.tokenizer.stop_ids,
            model=model,
            device=device,
        )

    def record(self) -> dict:
        """The preparation as the stage summary records it (no array content)."""
        arrays = self.arrays
        return {
            "gpt2_snapshot": self.gpt2.as_posix(),
            "tokenizer": self.tokenizer.identity,
            "arrays": {
                "identity": arrays.identity,
                "directory": arrays.directory.as_posix(),
                **{key: value for key, value in arrays.record.items() if key not in RECORD_OMITS},
            },
            "banks": {name: bank.record() for name, bank in self.banks.items()},
            "seconds": self.seconds,
        }


# --------------------------------------------------------------------------------------------------
# Locations and the seams the tests replace
# --------------------------------------------------------------------------------------------------


def gpt2_snapshot(ctx: RunContext) -> Path:
    """The pinned GPT-2 snapshot (weights and tokenizer files) of the profile."""
    viecap = ctx.config.viecap
    return snapshot_path(
        ctx.path(ctx.config.models.cache_directory), viecap.gpt2_repo, viecap.gpt2_revision
    )


def open_text_encoder(ctx: RunContext) -> TextEncoder:
    """The CLIP text tower of the pinned checkpoint (on ``[experiment] device``)."""
    from ..encoders.clip import ClipTextEncoder

    return ClipTextEncoder(ctx.config.models, ctx.root, ctx.config.experiment.device)


def vocabulary_directory(ctx: RunContext) -> Path:
    return ctx.path(ctx.config.viecap.vocabulary_directory)


def needed_vocabularies(viecap: ViecapConfig) -> tuple[str, ...]:
    """The retrieval vocabularies of the benchmarks' entries, each once, in the order of the
    ``[viecap.retrieval]`` table."""
    return tuple(dict.fromkeys(entry.vocabulary for entry in viecap.retrieval.values()))


# --------------------------------------------------------------------------------------------------
# Arrays
# --------------------------------------------------------------------------------------------------


def build_arrays(ctx: RunContext, tokenizer: Gpt2Tokenizer) -> ViecapArrays:
    """The arrays of the caption table of stage 01 (read from the cache when they exist)."""
    nlp = load_tagger(ctx.path(layout.SPACY_MODEL))
    return build_viecap_arrays(
        layout.prepare_dir(ctx) / layout.TABLES / "captions.jsonl",
        nlp,
        tokenizer,
        ctx.config.viecap,
        objects=load_vocabulary("vg_objects", vocabulary_directory(ctx)),
        cache_directory=ctx.path(VIECAP_CACHE),
        n_process=1,
    )


# --------------------------------------------------------------------------------------------------
# Entity banks
# --------------------------------------------------------------------------------------------------


def bank_identity(ctx: RunContext, name: str) -> dict:
    """What the bank of vocabulary ``name`` is a function of."""
    models = ctx.config.models
    return {
        "rules": BANK_RULES,
        "vocabulary": name,
        "vocabulary_sha256": sha256_file(vocabulary_path(name, vocabulary_directory(ctx))),
        "templates_sha256": ordered_strings_sha256(PROMPT_TEMPLATES),
        "encoder": {"model": models.clip_id, "revision": models.clip_revision},
    }


def retrieval_banks(ctx: RunContext, names: Sequence[str]) -> dict[str, Bank]:
    """The banks of the vocabularies ``names`` (made and cached when missing, else read)."""
    directory = vocabulary_directory(ctx)
    banks: dict[str, Bank] = {}
    encoder: TextEncoder | None = None
    try:
        for name in dict.fromkeys(names):
            classes = load_vocabulary(name, directory)
            identity = bank_identity(ctx, name)
            key = hash_json(identity)
            target = ctx.path(VIECAP_CACHE) / BANKS / key
            if (target / "record.json").is_file():
                embeddings = np.load(target / "bank.npy")
                require(
                    embeddings.ndim == 2 and len(embeddings) == len(classes),
                    f"The bank {target} does not match the vocabulary {name!r}",
                    repair=f"Delete {target} to build it again",
                )
                seconds = read_json(target / "record.json")["seconds"]
                banks[name] = Bank(name, classes, embeddings, key, target, True, seconds)
                continue
            if encoder is None:
                encoder = open_text_encoder(ctx)
            clock = time.perf_counter()
            embeddings = build_entity_bank(encoder, classes, PROMPT_TEMPLATES)
            seconds = time.perf_counter() - clock
            save_npy(target / "bank.npy", embeddings)
            write_json(
                target / "record.json",
                {"identity": identity, "classes": len(classes), "seconds": seconds},
            )  # last: it marks a finished bank
            logger.info("Entity bank %s (%d classes) built in %.1f s", name, len(classes), seconds)
            banks[name] = Bank(name, classes, embeddings, key, target, False, seconds)
    finally:
        if encoder is not None:
            del encoder
            torch.cuda.empty_cache()  # the text tower leaves the GPU before any model loads
    return banks


# --------------------------------------------------------------------------------------------------
# The preparation
# --------------------------------------------------------------------------------------------------


def prepare(ctx: RunContext) -> Preparation:
    """Tokenizer, arrays and banks of the profile; everything that is missing is made, the rest
    is read. Stops with a message that names the missing resource (snapshot, vocabulary, spaCy
    model)."""
    clock = time.perf_counter()
    snapshot = gpt2_snapshot(ctx)
    tokenizer = Gpt2Tokenizer(snapshot)
    arrays = build_arrays(ctx, tokenizer)
    banks = retrieval_banks(ctx, needed_vocabularies(ctx.config.viecap))
    return Preparation(tokenizer, arrays, banks, snapshot, time.perf_counter() - clock)
