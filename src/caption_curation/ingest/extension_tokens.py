"""Token arrays of the CC3M and SS1M extension sources: the locked sample and the PTB plus
encode_captions tokens."""

from __future__ import annotations

import codecs
import random
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn

import numpy as np

from ..data.tables import caption_record, stable_source_id
from ..data.vocabulary import read_vocabulary
from ..utils.env import ensure_java_on_path, ptb_tokenizer_jar
from ..utils.integrity import require, sha256_file
from .tokens import UNKNOWN, finish_token_arrays, open_token_maps, word_indices


def locked_extension_sample(
    corpus: Path, *, source: str, count: int, seed: int = 1234
) -> tuple[list[dict], dict]:
    """A reproducible reservoir sample of ``count`` captions (Algorithm R; ``count`` is
    ``[extensions] count`` of the dataset catalog), then ascending source row.

    This is a new sample: the original SynC sample IDs were not released. Source rows and duplicates
    keep separate identities.
    """
    require(
        source in ("cc3m", "ss1m"),
        "Only the CC3M and SS1M extension sources take a locked sample",
        repair="Use the cc3m or ss1m profile",
    )
    digest = sha256_file(corpus)

    def rows() -> Iterator[tuple[int, str]]:
        if source == "ss1m" and corpus.suffix.lower() == ".pkl":
            yield from original_ss1m_rows(corpus)
            return
        with corpus.open(encoding="utf-8") as stream:
            for offset, line in enumerate(stream):
                text = line.rstrip("\r\n").split("\t", 1)[0] if source == "cc3m" else line.strip()
                yield offset, text

    generator, reservoir, valid = random.Random(seed), [], 0
    for offset, text in rows():
        if not text.strip():
            continue
        if valid < count:
            reservoir.append((offset, text))
        else:
            position = generator.randrange(valid + 1)
            if position < count:
                reservoir[position] = (offset, text)
        valid += 1
    require(
        valid >= count, f"{corpus} has fewer than {count} valid captions", repair="Check the corpus"
    )
    reservoir.sort(key=lambda row: row[0])
    namespace = source + "-original-corpus"
    captions = [
        caption_record(
            stable_source_id("caption", namespace, str(offset), digest),
            text,
            namespace,
            str(offset),
            digest,
            None,
        )
        for offset, text in reservoir
    ]
    lock = {
        "source": source,
        "corpus_sha256": digest,
        "valid_source_rows": valid,
        "count": count,
        "seed": seed,
        "algorithm": "Python Random reservoir Algorithm R, then ascending source row",
        "selected_source_rows": [offset for offset, _ in reservoir],
    }
    return captions, lock


def extension_token_arrays(
    output: Path, captions: Sequence[dict], vocabulary_path: Path, *, max_length: int = 20
) -> dict:
    """Stanford PTB (lowercase, pycocoevalcap punctuation list) + PCM-Net encode_captions.

    Width is max_length + 1 with BOS/EOS 0 and padding -1; a caption longer than max_length keeps a
    non-EOS last target, exactly as upstream ``tools/msvd_preprocess.py``.
    """
    import pycocoevalcap.tokenizer.ptbtokenizer as ptb

    java = ensure_java_on_path()
    jar = ptb_tokenizer_jar()
    output.mkdir(parents=True, exist_ok=True)
    raw, tokenized = output / "ptb-input.txt", output / "ptb-output.txt"
    raw.write_text(
        "".join(
            caption["text"].replace("\n", " ").replace("\r", " ") + "\n" for caption in captions
        ),
        encoding="utf-8",
    )
    command = [
        java,
        "-cp",
        str(jar),
        "edu.stanford.nlp.process.PTBTokenizer",
        "-preserveLines",
        "-lowerCase",
    ]
    # The captions go in through stdin: the tokenizer splits a file argument at spaces, and the
    # project directory may have some ("Unable to resolve ... as either class path, filename or
    # URL"); the tokens are byte-identical to those of a file argument.
    with (
        raw.open("rb") as stdin,
        tokenized.open("wb") as stdout,
        (output / "ptb-stderr.log").open("wb") as stderr,
    ):
        subprocess.run(command, stdin=stdin, stdout=stdout, stderr=stderr, check=True)
    words = word_indices(read_vocabulary(vocabulary_path))
    width = max_length + 1
    inputs, targets, _ = open_token_maps(output, len(captions), width, np.int64, np.int64, False)
    with tokenized.open(encoding="utf-8") as lines:
        for position, _caption in enumerate(captions):
            line = lines.readline()
            require(
                bool(line), "The PTB tokenizer dropped a caption", repair="Rerun the prepare stage"
            )
            tokens = [
                word for word in line.strip().split(" ") if word and word not in ptb.PUNCTUATIONS
            ]
            encoded = [words.get(word, words[UNKNOWN]) for word in tokens]
            inputs[position] = 0
            targets[position] = -1
            inputs[position, 1 : min(len(encoded), max_length) + 1] = encoded[:max_length]
            targets[position, : min(len(encoded), max_length)] = encoded[:max_length]
            if len(encoded) <= max_length:
                targets[position, len(encoded)] = 0
            else:
                targets[position, max_length] = encoded[max_length]
        require(
            not lines.read().strip(),
            "The PTB tokenizer produced extra rows",
            repair="Rerun the prepare stage",
        )
    shutil.copyfile(tokenized, output / "ptb-tokens.txt")
    raw.unlink()
    tokenized.unlink()
    return finish_token_arrays(
        output,
        captions,
        (inputs, targets),
        {
            "policy": "Stanford PTB 3.4.1 lowercase + PCM-Net encode_captions (max length 20)",
            "width": width,
            "vocabulary_sha256": sha256_file(vocabulary_path),
            "tokenizer_jar_sha256": sha256_file(jar),
            "official_loss_scores": False,
            "author_arrays_reproduced": False,
        },
    )


def original_ss1m_rows(path: Path) -> Iterator[tuple[int, str]]:
    """Stream the SS1M protocol-0 pickle (a list of token lists) without unpickling objects.

    Only MARK/LIST/PUT/STRING/GET/APPEND/STOP opcodes over ASCII strings are accepted; each caption
    is its tokens between the literal ``<S>`` and ``</S>`` joined by spaces.
    """
    with Path(path).open("rb") as stream:
        root_created = marked = False
        row: list[str] | None = None
        token: str | None = None
        next_memo: int | None = None
        marker_memo: dict[int, str] = {}
        row_index = 0

        def fail(message: str) -> NoReturn:
            raise ValueError(f"Invalid SS1M protocol-0 corpus at byte {stream.tell()}: {message}")

        def line() -> bytes:
            value = stream.readline(16385)
            if not value.endswith(b"\n") or len(value) > 16384:
                fail("missing newline or excessive opcode argument")
            return value[:-1]

        while True:
            opcode = stream.read(1)
            if opcode == b"(":
                if marked or row is not None or token is not None:
                    fail("nested or misplaced MARK")
                marked = True
            elif opcode == b"l":
                if not marked or token is not None or row is not None:
                    fail("LIST must consume an empty root or caption MARK")
                marked = False
                if root_created:
                    row = []
                else:
                    root_created = True
            elif opcode == b"p":
                if not root_created or marked:
                    fail("PUT without a value")
                value = line()
                if not value.isdigit():
                    fail("memo index must be a decimal integer")
                index = int(value)
                if (next_memo is None and index not in (0, 1)) or (
                    next_memo is not None and index != next_memo
                ):
                    fail("memo indices must be sequential")
                next_memo = index + 1
                if token in ("<S>", "</S>"):
                    marker_memo[index] = token
                    if len(marker_memo) > 4096:
                        fail("boundary-marker memo exceeds the bounded format")
            elif opcode in (b"S", b"g"):
                if not root_created or row is None or marked or token is not None:
                    fail("token outside a caption list")
                value = line()
                if opcode == b"g":
                    if not value.isdigit() or int(value) not in marker_memo:
                        fail("GET must reference a boundary marker")
                    token = marker_memo[int(value)]
                else:
                    if len(value) < 2 or value[:1] not in (b"'", b'"') or value[-1:] != value[:1]:
                        fail("STRING must have matching quotes")
                    try:
                        token = codecs.escape_decode(value[1:-1])[0].decode("ascii")
                    except (ValueError, UnicodeError) as error:
                        fail(f"STRING is not an ASCII token: {error}")
            elif opcode == b"a":
                if row is None or marked:
                    fail("APPEND without a caption or token")
                if token is not None:
                    row.append(token)
                    token = None
                    if len(row) > 4096:
                        fail("caption exceeds the bounded token count")
                else:
                    if len(row) < 2 or row[0] != "<S>" or row[-1] != "</S>":
                        fail("caption must start with <S> and end with </S>")
                    text = " ".join(row[1:-1])
                    row = None
                    yield row_index, text
                    row_index += 1
            elif opcode == b".":
                if not root_created or marked or row is not None or token is not None:
                    fail("STOP before the caption list is complete")
                if stream.read(1):
                    fail("trailing bytes after STOP")
                return
            elif not opcode:
                fail("missing STOP")
            else:
                fail(f"unsupported opcode {opcode!r}")
