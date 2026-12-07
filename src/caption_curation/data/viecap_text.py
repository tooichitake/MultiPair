"""The text side of the ViECap captioner: the GPT-2 tokenizer and the hard prompt "There are e1,
e2, e3 in image." (the release's template of ``compose_discrete_prompts``; no entity: "There are
something in image.").

The caption target of a training pair is the caption string the release builds its training
pickles from (``normalise_caption``: ``load_annotations.py::load_coco_captions``), encoded as
``CaptionsDataset.py`` does, ``tokenizer.encode(caption)``: no leading space and no end token; the
final period of the normalised string is what teaches the model to stop. ``data.viecap_arrays``
holds the token ids.
The hard prompt is assembled from token ids that were cut once per vocabulary entry: GPT-2's
byte-level BPE splits a string at every word that starts with a space, so the concatenation of
the pieces equals the tokenization of the whole prompt string.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..utils.integrity import require, sha256_file
from ..utils.io import hash_json
from .viecap_stopwords import PUNCTUATION  # the release's punctuation list (one list for both uses)

PROMPT_HEAD = "There are"
PROMPT_SEPARATOR = ","
PROMPT_TAIL = " in image."
PROMPT_NO_ENTITY = " something"
TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "merges.txt")
STOP_TEXTS = (".", " .")  # the release's end_of_sentences: a caption ends on the token of either


def normalise_caption(caption: str) -> str:
    """The caption as the release's ``load_coco_captions`` writes it: stripped, lower-cased when it
    is all capitals (``isupper``), the first character capitalised, a period appended when the
    last character is no punctuation mark of ``PUNCTUATION``."""
    caption = caption.strip()
    require(bool(caption), "A caption is empty", repair="Check the caption table of stage 01")
    if caption.isupper():
        caption = caption.lower()
    caption = caption[0].upper() + caption[1:]
    return caption if caption[-1] in PUNCTUATION else caption + "."


def scoring_text(decoded: str) -> str:
    """The text the metrics read: lower case, every run of white space (a decoded line break, a
    form feed) one blank, no surrounding blanks, no final period."""
    text = " ".join(decoded.split()).lower()
    return text[:-1].rstrip() if text.endswith(".") else text


class TextTokenizer(Protocol):
    """The tokenizer interface of the ViECap data side (``Gpt2Tokenizer`` implements it)."""

    identity: str  # a hash of everything that decides the ids

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        """The token ids of every text, with no special token added."""


class Gpt2Tokenizer:
    """GPT-2's byte-level BPE from the pinned snapshot (``tokenizer.json``), read offline."""

    def __init__(self, snapshot_directory: Path | str) -> None:
        from tokenizers import Tokenizer

        directory = Path(snapshot_directory)
        for name in TOKENIZER_FILES:
            require(
                (directory / name).is_file(),
                f"{directory / name} is missing",
                repair="Fetch the GPT-2 snapshot with tools/fetch_hf_snapshot.py",
            )
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # As in the release: the last token of the encoding of each stop text (GPT-2: 13 and 764).
        self.stop_ids: tuple[int, ...] = tuple(ids[-1] for ids in self.encode(STOP_TEXTS))
        self.identity: str = hash_json(
            {name: sha256_file(directory / name) for name in TOKENIZER_FILES}
        )

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(list(texts), add_special_tokens=False)
        return [encoding.ids for encoding in encodings]

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=True)


@dataclass(frozen=True)
class PromptPieces:
    """Token ids of the parts of the hard prompt ``There are e1, e2 in image.``.

    ``entities[i]`` holds the ids of ``" " + name[i]`` for entry ``i`` of the entity table (leading
    space, so a multi-word name is cut at its words exactly as inside the full string).
    """

    head: tuple[int, ...]  # "There are"
    entities: tuple[tuple[int, ...], ...]  # one piece per vocabulary entry, " name"
    separator: tuple[int, ...]  # ","
    tail: tuple[int, ...]  # " in image."
    nothing: tuple[int, ...]  # " something", the list of a prompt without entity

    @classmethod
    def build(cls, tokenizer: TextTokenizer, entity_names: Sequence[str]) -> PromptPieces:
        """The pieces of a table of entity names (each cut as ``" " + name``)."""
        return cls.from_entity_pieces(tokenizer, tokenizer.encode([f" {n}" for n in entity_names]))

    @classmethod
    def from_entity_pieces(
        cls, tokenizer: TextTokenizer, entity_pieces: Sequence[Sequence[int]]
    ) -> PromptPieces:
        """The pieces from entity pieces that were cut before (the arrays cache stores them)."""
        head, separator, tail, nothing = tokenizer.encode(
            [PROMPT_HEAD, PROMPT_SEPARATOR, PROMPT_TAIL, PROMPT_NO_ENTITY]
        )
        return cls(
            tuple(head),
            tuple(tuple(int(i) for i in piece) for piece in entity_pieces),
            tuple(separator),
            tuple(tail),
            tuple(nothing),
        )


def build_prompt_ids(piece_ids: PromptPieces, entity_ids: Sequence[int]) -> list[int]:
    """The token ids of the hard prompt of the entities ``entity_ids`` (entity table indices).

    No entity gives ``There are something in image.``; the template is the same at training and
    at inference.
    """
    ids = list(piece_ids.head)
    if not entity_ids:
        ids.extend(piece_ids.nothing)
    for position, entity in enumerate(entity_ids):
        if position:
            ids.extend(piece_ids.separator)
        ids.extend(piece_ids.entities[entity])
    ids.extend(piece_ids.tail)
    return ids


def prompt_text(entity_table: Sequence[str], entity_ids: Sequence[int]) -> str:
    """The hard prompt as a string (``There are woman, cat in image.``)."""
    if not entity_ids:
        return f"{PROMPT_HEAD}{PROMPT_NO_ENTITY}{PROMPT_TAIL}"
    listed = "".join(
        f"{PROMPT_SEPARATOR if position else ''} {entity_table[entity]}"
        for position, entity in enumerate(entity_ids)
    )
    return f"{PROMPT_HEAD}{listed}{PROMPT_TAIL}"
