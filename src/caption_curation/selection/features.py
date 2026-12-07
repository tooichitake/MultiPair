"""The 101 render-free features of every caption.

"Render-free" means nothing here looks at a render: the inputs are the stage-02 products of the
SynC front end over the SD pool (round-trip scores of the Top-15, the Top-50 similarities and
indices, the reverse Top-2 of every picture, the SD-only ``flow`` pairs), the caption texts and
three embedding arrays (MiniLM text, SigLIP2 text, SigLIP2 vector of the caption's SD picture).
The SD picture of caption ``i`` is picture row ``i`` (the pool is one picture per caption).

Seven groups, in this column order (the relative order of the 2026-11-05 study, whose 108-column
``features.npz`` is the regression fixture; of the study's 17 text columns the seven that depend
on English are not part of the method, and its two rare-word counts are ``n_rare`` and
``n_very_rare`` here)::

    sd_candidates   13   best/second/mean/min round trip, candidates at/above theta, SD similarities
    own_pictures     6   rank, round trip and SigLIP2 cosine of the caption's own SD picture
    sd_flow          6   what the SD-only flow did to the caption and how crowded its picture is
    hubness          6   reverse Top-2 hits, in-degree and "need" of the caption's SD picture
    neighbourhood    3   best round trip of the captions whose pictures the caption retrieves
    text            10   length, the source's own word frequencies, rare-word counts, duplicates
    typicality      57   per embedding space: nearest k-means centre, cosine to the mean, cluster
                         size and 16 principal components (see ``typicality``)

Per-row groups work on blocks; the others use corpus-level statistics (in-degrees, word counts,
the 30 % quantile of the best round trip, the k-means fit) and so need every caption. Everything
is streamed: the large arrays are read in blocks and released behind the read.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import SelectionConfig
from ..retrieval.frontend import EDGE_SCORES, FORWARD_INDICES
from ..utils.integrity import require
from ..utils.io import load_npz, save_npz
from ..utils.memory import iter_blocks, release_input
from . import typicality
from .columns import (
    HUBNESS,
    NEIGHBOURHOOD,
    OWN_PICTURES,
    SD_CANDIDATES,
    SD_FLOW,
    TEXT,
    flow_columns,
    hubness_columns,
    neighbourhood_columns,
    own_picture_columns,
    sd_candidate_columns,
    text_columns,
)
from .pilot import cosine_rows

logger = logging.getLogger(__name__)

# File names of the stage-02 prefix directory (``retrieval.frontend`` names the first two).
TOP50_INDICES = "forward_top50_indices.npy"
TOP50_SIMILARITIES = "forward_top50_similarities.npy"
REVERSE_TOP50_INDICES = "reverse_top50_indices.npy"


def group_names(config: SelectionConfig) -> dict[str, tuple[str, ...]]:
    """Group name -> its column names, in table order."""
    groups = {
        "sd_candidates": SD_CANDIDATES,
        "own_pictures": OWN_PICTURES,
        "sd_flow": SD_FLOW,
        "hubness": HUBNESS,
        "neighbourhood": NEIGHBOURHOOD,
        "text": TEXT,
    }
    for space in typicality.SPACES:
        groups[f"typicality_{space}"] = typicality.column_names(space, config.num_components)
    return groups


def feature_names(config: SelectionConfig) -> tuple[str, ...]:
    return tuple(name for names in group_names(config).values() for name in names)


# --------------------------------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureTable:
    """``values[i, j]`` is the feature ``names[j]`` of caption ``i`` (float32, all finite)."""

    names: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        require(
            self.values.ndim == 2 and self.values.shape[1] == len(self.names),
            f"A feature table of shape {self.values.shape} with {len(self.names)} names",
            repair="Build the table with FeatureTable.from_columns",
        )
        require(
            len(set(self.names)) == len(self.names),
            "Feature names are not unique",
            repair="Build the table with FeatureTable.from_columns",
        )

    def __len__(self) -> int:
        return len(self.values)

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.names.index(name)]

    @classmethod
    def from_columns(cls, columns: Mapping[str, np.ndarray], order: Sequence[str]) -> FeatureTable:
        """The table with the columns of ``order`` (all must be given, nothing else may be)."""
        require(
            set(columns) == set(order) and len(order) == len(set(order)),
            "The computed feature columns differ from the registered ones: "
            f"missing {sorted(set(order) - set(columns))}, "
            f"extra {sorted(set(columns) - set(order))}",
            repair="Fix the group functions or SelectionConfig.num_components",
        )
        size = len(next(iter(columns.values())))
        values = np.empty((size, len(order)), dtype=np.float32)
        for index, name in enumerate(order):
            column = np.asarray(columns[name], dtype=np.float32)
            require(
                column.shape == (size,),
                f"Feature {name} has shape {column.shape}, expected ({size},)",
                repair="Fix the group function that writes it",
            )
            values[:, index] = column
        require(
            bool(np.isfinite(values).all()),
            "A feature is not finite",
            repair="Check the stage-02 products and the embeddings for NaN rows",
        )
        return cls(tuple(order), values)

    def save(self, path: Path | str) -> Path:
        return save_npz(path, X=self.values, names=np.array(self.names))

    @classmethod
    def load(cls, path: Path | str) -> FeatureTable:
        arrays = load_npz(path)
        return cls(tuple(str(name) for name in arrays["names"]), arrays["X"].astype(np.float32))


# --------------------------------------------------------------------------------------------------
# Inputs and assembly
# --------------------------------------------------------------------------------------------------


@dataclass
class FeatureInputs:
    """The arrays the features are computed from (memory maps are fine: they are read in blocks).

    ``edge_scores``/``forward_indices`` ``[N, 15]``, ``top50_indices``/``top50_similarities``
    ``[N, 50]``, ``reverse_top2`` ``[N, 2]`` (the two captions that retrieve each SD picture
    first), the SD-only flow pairs in caption order (``flow_image_row``, ``flow_rank``,
    ``flow_score``, each ``[N]``), ``texts`` (N strings) and ``embeddings`` (a mapping
    ``sbert``, ``sigtext``, ``sigimg`` -> ``[N, d]``). ``min_score`` is the source's own: the lowest
    round-trip score ``sync`` keeps in stage 02, the score that counts as served (``theta`` of the
    column names; COCO: 0.75390625), so a source of another size or pool is judged by its own
    minimum score.
    """

    texts: Sequence[str]
    edge_scores: np.ndarray
    forward_indices: np.ndarray
    top50_indices: np.ndarray
    top50_similarities: np.ndarray
    reverse_top2: np.ndarray
    flow_image_row: np.ndarray
    flow_rank: np.ndarray
    flow_score: np.ndarray
    embeddings: Mapping[str, np.ndarray]
    min_score: float

    def __post_init__(self) -> None:
        size = len(self.texts)
        sized = {
            "edge_scores": self.edge_scores,
            "forward_indices": self.forward_indices,
            "top50_indices": self.top50_indices,
            "top50_similarities": self.top50_similarities,
            "reverse_top2": self.reverse_top2,
            "flow_image_row": self.flow_image_row,
            "flow_rank": self.flow_rank,
            "flow_score": self.flow_score,
            **{f"embeddings[{name}]": array for name, array in self.embeddings.items()},
        }
        wrong = {name: len(array) for name, array in sized.items() if len(array) != size}
        require(
            not wrong,
            f"Feature inputs with a row count other than the {size} captions: {wrong}",
            repair="Use the stage-02 products of the same source and the same caption table",
        )
        require(
            tuple(self.embeddings) == typicality.SPACES,
            f"The embeddings must be {typicality.SPACES}, got {tuple(self.embeddings)}",
            repair="Pass sbert, sigtext and sigimg in this order",
        )

    @classmethod
    def from_frontend_files(
        cls,
        prefix: Path | str,
        embeddings: Mapping[str, Path | str],
        flow_pairs: Path | str,
        texts: Sequence[str],
        *,
        min_score: float,
        chunk_rows: int = 100_000,
    ) -> FeatureInputs:
        """Open the stage-02 products: the ``prefix`` directory of the SynC front end, one
        ``.npy`` file per embedding space, the ``pairs.npz`` of the ``flow`` arm."""
        prefix = Path(prefix)
        edge = np.load(prefix / EDGE_SCORES)
        reverse = np.load(prefix / REVERSE_TOP50_INDICES, mmap_mode="r")
        reverse_top2 = np.empty((len(reverse), 2), dtype=reverse.dtype)
        for start, block in iter_blocks(reverse, chunk_rows):
            reverse_top2[start : start + len(block)] = block[:, :2]
        flow = load_npz(flow_pairs)
        require(
            len(flow["caption_row"]) == len(edge)
            and bool((flow["caption_row"] == np.arange(len(edge))).all()),
            "The flow pairs do not cover every caption in row order",
            repair="Pass the pairs of the SD-only 'flow' arm (one pair per caption)",
        )
        return cls(
            texts=texts,
            edge_scores=edge,
            forward_indices=np.load(prefix / FORWARD_INDICES),
            top50_indices=np.load(prefix / TOP50_INDICES, mmap_mode="r"),
            top50_similarities=np.load(prefix / TOP50_SIMILARITIES, mmap_mode="r"),
            reverse_top2=reverse_top2,
            flow_image_row=flow["image_row"],
            flow_rank=flow["rank"],
            flow_score=flow["score"],
            embeddings={
                name: np.load(embeddings[name], mmap_mode="r") for name in typicality.SPACES
            },
            min_score=min_score,
        )


@contextmanager
def _timed(group: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    logger.info("selection features: %s in %.1f s", group, time.perf_counter() - start)


def direct_columns(inputs: FeatureInputs, config: SelectionConfig) -> dict[str, np.ndarray]:
    """The 51 columns that need no clustering fit: every group but ``typicality``."""
    size = len(inputs.texts)
    best = inputs.edge_scores.max(1)
    with _timed("fit_sd"):
        fit_sd = cosine_rows(
            inputs.embeddings["sigtext"], inputs.embeddings["sigimg"], chunk_rows=config.chunk_rows
        )
    columns: dict[str, np.ndarray] = {}

    with _timed("sd_candidates, own_pictures"):
        per_row = {name: np.empty(size, dtype=np.float32) for name in SD_CANDIDATES + OWN_PICTURES}
        for start in range(0, size, config.chunk_rows):
            stop = min(start + config.chunk_rows, size)
            edge = inputs.edge_scores[start:stop]
            top50_similarities = np.array(inputs.top50_similarities[start:stop])
            block = sd_candidate_columns(edge, top50_similarities, theta=inputs.min_score)
            block.update(
                own_picture_columns(
                    np.arange(start, stop),
                    edge,
                    inputs.forward_indices[start:stop],
                    np.array(inputs.top50_indices[start:stop]),
                    top50_similarities,
                    fit_sd[start:stop],
                )
            )
            for name, values in block.items():
                per_row[name][start:stop] = values
            release_input(inputs.top50_similarities)
            release_input(inputs.top50_indices)
        columns.update(per_row)
    with _timed("sd_flow"):
        columns.update(
            flow_columns(best, inputs.flow_image_row, inputs.flow_rank, inputs.flow_score)
        )
    with _timed("hubness"):
        columns.update(
            hubness_columns(
                best, inputs.forward_indices, inputs.top50_indices, inputs.reverse_top2, config
            )
        )
    with _timed("neighbourhood"):
        columns.update(neighbourhood_columns(best, inputs.forward_indices, theta=inputs.min_score))
    with _timed("text"):
        columns.update(text_columns(inputs.texts, config.rare_word_shares))
    return columns


def compute_features(
    inputs: FeatureInputs, config: SelectionConfig
) -> tuple[FeatureTable, dict[str, typicality.TypicalitySpace]]:
    """The 101 columns of every caption and the fitted typicality spaces (for the record)."""
    columns = direct_columns(inputs, config)
    with _timed("typicality"):
        typicality_part, spaces = typicality.typicality_columns(inputs.embeddings, config)
    columns.update(typicality_part)
    return FeatureTable.from_columns(columns, feature_names(config)), spaces
