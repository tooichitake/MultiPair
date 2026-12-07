"""Stand-ins for spaCy and for GPT-2's tokenizer, for the data side of the ViECap captioner.

``FakeNlp`` tags the words of a given noun set ``NN`` (and ``NNS`` with an ``s`` ending that its
lemma removes) and every other word ``XX``; ``PieceTokenizer`` cuts a text with GPT-2's
pre-tokenization pattern and gives every piece a stable id, so that the property "the pieces of a
prompt concatenate to the tokenization of the whole prompt" holds for it exactly as for the BPE.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import regex

GPT2_PATTERN = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


@dataclass(frozen=True)
class FakeToken:
    i: int
    tag_: str
    lemma_: str


class FakeNlp:
    """``nlp.pipe`` over texts: a word of ``nouns`` is a noun, ``<noun>s`` its plural."""

    def __init__(self, nouns: Iterable[str]) -> None:
        self.nouns = set(nouns)
        self.calls = 0
        self.meta = {"lang": "en", "name": "fake_sm", "version": "1.0.0"}

    def pipe(self, texts: Iterable[str], batch_size: int = 1, n_process: int = 1) -> Iterator:
        assert batch_size > 0 and n_process > 0
        for text in texts:
            self.calls += 1
            yield [self.token(index, word) for index, word in enumerate(text.split())]

    def token(self, index: int, word: str) -> FakeToken:
        if word in self.nouns:
            return FakeToken(index, "NN", word.capitalize())  # a lemma in capitals: lower-cased
        if word.endswith("s") and word[:-1] in self.nouns:
            return FakeToken(index, "NNS", word[:-1])
        return FakeToken(index, "XX", word)


class PieceTokenizer:
    """GPT-2's pre-tokenization with one id per piece (crc32 of the piece modulo ``modulus``).

    ``decode`` (token ids to text) and ``stop_ids`` make it a stand-in for ``Gpt2Tokenizer`` where
    a decode reads them."""

    def __init__(
        self,
        modulus: int = 50000,
        *,
        decode: Callable[[Sequence[int]], str] | None = None,
        stop_ids: tuple[int, ...] = (),
        identity: str = "piece-tokenizer",
    ) -> None:
        self.modulus, self.stop_ids, self.identity = modulus, stop_ids, identity
        self._decode = decode

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        return [
            [zlib.crc32(piece.encode()) % self.modulus for piece in GPT2_PATTERN.findall(text)]
            for text in texts
        ]

    def decode(self, token_ids: Sequence[int]) -> str:
        if self._decode is None:
            raise RuntimeError("This PieceTokenizer was built without a text decoder")
        return self._decode(token_ids)
