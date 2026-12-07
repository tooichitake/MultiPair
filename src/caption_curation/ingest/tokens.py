"""Training captions and their PCM-Net decoder tokens.

Two token sources here, both value-preserving (the CC3M / SS1M extension sources are in
``extension_tokens``):

- COCO: the official PCM-Net training arrays, matched to each released caption by exact token
  content (``official_token_arrays``);
- Flickr30k: the official arrays bound through the authors' image-ID / prompt files
  (``id_aligned_token_arrays``).

Token arrays are row-aligned with the caption table (``input_ids.npy``, ``target_ids.npy`` and, when
published, ``official_loss_scores.npy``); ``token_identity.json`` records the ordered caption-ID
digest so a consumer can check the alignment cheaply.
"""

from __future__ import annotations

import pickle
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from ..data.vocabulary import read_vocabulary
from ..utils.integrity import int64_sha256, ordered_strings_sha256, require, sha256_file
from ..utils.io import write_json, write_jsonl
from .benchmarks import KarpathyRelease

FLICKR_TOKEN_WIDTHS = (20, 21)  # the published Flickr30k arrays are 20 or 21 tokens wide
UNKNOWN = "UNK"


def word_indices(vocabulary: Sequence[str]) -> dict[str, int]:
    words = {word: index for index, word in enumerate(vocabulary)}
    require(
        UNKNOWN in words,
        "The official vocabulary has no UNK entry",
        repair="Check the PCM-Net assets",
    )
    return words


def open_token_maps(
    output: Path,
    count: int,
    width: int,
    input_dtype: np.dtype | type,
    target_dtype: np.dtype | type,
    scores: bool,
) -> tuple[np.memmap, np.memmap, np.memmap | None]:
    output.mkdir(parents=True, exist_ok=True)
    inputs = np.lib.format.open_memmap(
        output / "input_ids.npy", mode="w+", dtype=input_dtype, shape=(count, width)
    )
    targets = np.lib.format.open_memmap(
        output / "target_ids.npy", mode="w+", dtype=target_dtype, shape=(count, width)
    )
    loss = (
        np.lib.format.open_memmap(
            output / "official_loss_scores.npy", mode="w+", dtype=np.float64, shape=(count,)
        )
        if scores
        else None
    )
    return inputs, targets, loss


def finish_token_arrays(
    output: Path, captions: Sequence[dict], arrays: Iterable[np.memmap | None], record: dict
) -> dict:
    for array in arrays:
        if array is not None:
            array.flush()
    record = {
        **record,
        "caption_count": len(captions),
        "caption_ids_sha256": ordered_strings_sha256(row["caption_id"] for row in captions),
        "arrays": sorted(path.name for path in output.glob("*.npy")),
    }
    write_json(output / "token_identity.json", record)
    return record


def _load_annotation(path: Path) -> list[dict]:
    """The trusted, pinned upstream token pickle."""
    with Path(path).open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


# --------------------------------------------------------------------------------------------------
# COCO: official arrays matched by exact token content
# --------------------------------------------------------------------------------------------------


def _content_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _authored_tokens(
    karpathy_images: Sequence[dict], vocabulary: Sequence[str], words: dict[str, int]
) -> dict[str, tuple[int, ...]]:
    """Official token IDs of every Karpathy training sentence, keyed by its normalized text.

    Each sentence is keyed by its raw text, its token text and its vocabulary-mapped token text.
    """
    unknown = words[UNKNOWN]
    authored: dict[str, tuple[int, ...]] = {}
    for image in karpathy_images:
        if image["split"] not in ("train", "restval"):
            continue
        for sentence in image["sentences"]:
            tokens = tuple(words.get(word, unknown) for word in sentence["tokens"])
            for text in (
                sentence["raw"],
                " ".join(sentence["tokens"]),
                " ".join(vocabulary[index] for index in tokens),
            ):
                key = _content_key(text)
                require(
                    authored.get(key, tokens) == tokens,
                    "Ambiguous official caption tokenization",
                    repair="Check the Karpathy annotation release",
                )
                authored[key] = tokens
    return authored


def _index_token_content(records: list[dict], database: Path) -> tuple[sqlite3.Connection, int]:
    """An on-disk index from the digest of every official target sequence to its location."""
    database.unlink(missing_ok=True)
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE tokens (digest TEXT, row_id INTEGER, sequence INTEGER)")
    width = None
    for row_id, record in enumerate(records):
        for sequence, (inputs, targets) in enumerate(
            zip(record["tokens_ids"], record["target_ids"], strict=True)
        ):
            inputs, targets = np.asarray(inputs), np.asarray(targets)
            require(
                inputs.ndim == 1 and inputs.shape == targets.shape,
                "Official token arrays have inconsistent shapes",
                repair="Check the PCM-Net annotation",
            )
            width = width or len(inputs)
            require(
                len(inputs) == width,
                "Official token widths differ",
                repair="Check the PCM-Net annotation",
            )
            connection.execute(
                "INSERT INTO tokens VALUES (?,?,?)",
                (int64_sha256(targets[targets > 0]), row_id, sequence),
            )
    require(
        width is not None,
        "The official annotation has no token arrays",
        repair="Check the PCM-Net annotation",
    )
    connection.execute("CREATE INDEX token_digest ON tokens(digest)")
    connection.commit()
    return connection, width


def _official_match(
    caption: dict,
    tokens: tuple[int, ...],
    connection: sqlite3.Connection,
    records: list[dict],
    width: int,
):
    """(inputs, targets, loss score, locations) of the official arrays of one caption.

    Every candidate location must hold the same arrays and score; a location of the caption's own
    source image is preferred. A token sequence longer than ``width`` also matches its truncation
    when the official last target is not EOS.
    """

    def lookup(values: Sequence[int] | np.ndarray) -> list[tuple[int, int]]:
        return connection.execute(
            "SELECT row_id,sequence FROM tokens WHERE digest=?", (int64_sha256(values),)
        ).fetchall()

    candidates = lookup(tokens)
    if len(tokens) > width:
        candidates.extend(
            (r, s) for r, s in lookup(tokens[:width]) if int(records[r]["target_ids"][s][-1]) > 0
        )
    same_source = [
        (r, s)
        for r, s in candidates
        if Path(str(records[r]["image_id"])).stem == Path(caption["source_key"]).stem
    ]
    candidates = same_source or candidates
    require(
        bool(candidates),
        f"No official token content for {caption['caption_id']}",
        repair="Check the PCM-Net annotation release",
    )
    first, locations = None, []
    inputs = targets = score = None
    for row_id, sequence in candidates:
        record = records[row_id]
        inputs = np.asarray(record["tokens_ids"][sequence])
        targets = np.asarray(record["target_ids"][sequence])
        score = record.get("clipscore")
        if score is not None and np.ndim(score):
            score = np.asarray(score).reshape(-1)[sequence]
        identity = (inputs.tobytes(), targets.tobytes(), None if score is None else float(score))
        require(
            first is None or first == identity,
            "Repeated caption content has conflicting official arrays or scores",
            repair="Check the PCM-Net annotation release",
        )
        first = identity
        locations.append([row_id, sequence])
    valid = targets[:-1] > 0
    require(
        int(inputs[0]) == 0 and np.array_equal(inputs[1:][valid], targets[:-1][valid]),
        "Official BOS/target shift is inconsistent",
        repair="Check the PCM-Net annotation release",
    )
    return inputs, targets, score, locations


def official_token_arrays(
    output: Path,
    captions: Sequence[dict],
    annotation: Path,
    vocabulary_path: Path,
    karpathy: KarpathyRelease,
) -> dict:
    """Copy the official PCM-Net token arrays of every released COCO caption, never retokenizing.

    Captions are matched through the official training-sentence tokens of the Karpathy release;
    repeated content is accepted only when every matching original array (and loss score) agrees.
    A shorter EOS-ended caption is never taken as evidence of truncation.
    """
    vocabulary = read_vocabulary(vocabulary_path)
    authored = _authored_tokens(karpathy.images, vocabulary, word_indices(vocabulary))
    records = _load_annotation(annotation)
    output.mkdir(parents=True, exist_ok=True)
    database = output / "official-token-content.sqlite"
    connection, width = _index_token_content(records, database)
    has_scores = all(record.get("clipscore") is not None for record in records)
    inputs_map, targets_map, scores_map = open_token_maps(
        output, len(captions), width, np.int64, np.int64, has_scores
    )
    lineage_rows = []
    for position, caption in enumerate(captions):
        tokens = authored.get(_content_key(caption["text"]))
        require(
            tokens is not None,
            f"Caption {caption['caption_id']} is absent from the official tokens",
            repair="Check that the released captions and the Karpathy release match",
        )
        inputs, targets, score, locations = _official_match(
            caption, tokens, connection, records, width
        )
        inputs_map[position], targets_map[position] = inputs, targets
        if scores_map is not None:
            require(
                np.isfinite(score),
                "Official loss score is not finite",
                repair="Check the annotation",
            )
            scores_map[position] = float(score)
        lineage_rows.append({"caption_row": position, "original_locations": locations})
    connection.close()
    database.unlink()
    write_jsonl(output / "lineage.jsonl", lineage_rows)
    return finish_token_arrays(
        output,
        captions,
        (inputs_map, targets_map, scores_map),
        {
            "policy": "official PCM-Net arrays, exact token-content match",
            "width": width,
            "annotation_sha256": sha256_file(annotation),
            "karpathy_sha256": karpathy.sha256,
            "vocabulary_sha256": sha256_file(vocabulary_path),
            "official_loss_scores": has_scores,
        },
    )


# --------------------------------------------------------------------------------------------------
# Flickr30k: official arrays bound through the authors' image-ID / prompt files
# --------------------------------------------------------------------------------------------------


def _check_flickr_sequence(inputs: np.ndarray, targets: np.ndarray, vocabulary_size: int) -> None:
    """BOS 0, in-vocabulary indices, the teacher-forcing shift and one EOS 0 then padding -1."""
    require(
        inputs[0] == 0
        and not np.any(inputs < 0)
        and not np.any(inputs >= vocabulary_size)
        and not np.any(targets < -1)
        and not np.any(targets >= vocabulary_size)
        and np.array_equal(inputs[1:], np.maximum(targets[:-1], 0)),
        "Official BOS, indices or teacher-forcing shift are invalid",
        repair="Check the annotation",
    )
    endings = np.flatnonzero(targets <= 0)
    if endings.size:
        end = int(endings[0])
        require(
            targets[end] == 0 and np.all(targets[end + 1 :] == -1),
            "Targets need one EOS 0 followed only by padding -1",
            repair="Check the annotation",
        )


def _flickr_records(records: list[dict], vocabulary_size: int):
    """(image ID -> (row, inputs, targets, score), width, (input, target) dtypes, all scored)."""
    by_id, width, dtypes, all_scores = {}, None, None, True
    for row_id, record in enumerate(records):
        source_id = str(record["image_id"])
        require(
            source_id not in by_id,
            "Official token records repeat an image ID",
            repair="Check the annotation",
        )
        inputs, targets = np.asarray(record["tokens_ids"]), np.asarray(record["target_ids"])
        require(
            inputs.ndim == 2
            and inputs.shape[0] == 1
            and inputs.shape == targets.shape
            and inputs.shape[1] in FLICKR_TOKEN_WIDTHS
            and inputs.dtype.kind in "iu"
            and targets.dtype.kind in "iu",
            "Each image needs one integer token sequence of width 20 or 21",
            repair="Check the annotation",
        )
        if width is None:
            width, dtypes = inputs.shape[1], (inputs.dtype, targets.dtype)
        require(
            inputs.shape[1] == width and (inputs.dtype, targets.dtype) == dtypes,
            "Official token arrays differ in width or dtype",
            repair="Check the annotation",
        )
        inputs, targets = inputs[0], targets[0]
        _check_flickr_sequence(inputs, targets, vocabulary_size)
        score = record.get("clipscore")
        if score is None:
            all_scores = False
        else:
            values = np.asarray(score)
            require(
                values.size == 1 and np.isfinite(values).all(),
                "One finite clipscore per image is required",
                repair="Check the annotation",
            )
            score = float(values.reshape(-1)[0])
        by_id[source_id] = (row_id, inputs, targets, score)
    return by_id, width, dtypes, all_scores


def id_aligned_token_arrays(
    output: Path, captions: Sequence[dict], annotation: Path, vocabulary_path: Path
) -> dict:
    """Copy the official arrays through the published image-ID binding (no prompt rebuild)."""
    vocabulary = read_vocabulary(vocabulary_path)
    by_id, width, dtypes, all_scores = _flickr_records(
        _load_annotation(annotation), len(vocabulary)
    )
    keys = [Path(caption["source_key"]).stem for caption in captions]
    require(
        len(by_id) == len(captions) and set(by_id) == set(keys),
        "Official token IDs differ from the published conditioning IDs",
        repair="Check the metadata files",
    )
    inputs_map, targets_map, scores_map = open_token_maps(
        output, len(captions), width, dtypes[0], dtypes[1], all_scores
    )
    for position, key in enumerate(keys):
        _, inputs, targets, score = by_id[key]
        inputs_map[position], targets_map[position] = inputs, targets
        if scores_map is not None:
            scores_map[position] = score
    return finish_token_arrays(
        output,
        captions,
        (inputs_map, targets_map, scores_map),
        {
            "policy": "official PCM-Net arrays bound by the published image IDs",
            "width": width,
            "annotation_sha256": sha256_file(annotation),
            "vocabulary_sha256": sha256_file(vocabulary_path),
            "official_loss_scores": all_scores,
        },
    )
