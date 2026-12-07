"""How typical a vector is among all vectors of its space: 19 columns per embedding space.

For one embedding space (MiniLM text, SigLIP2 text, or the SigLIP2 vector of the caption's SD
picture) the vectors are normalised to unit length and

* ``<space>_near_centroid``    cosine to the nearest of ``num_clusters`` k-means centres (isolation:
                               a low value is an atypical caption),
* ``<space>_to_mean``          cosine to the unit mean vector,
* ``<space>_cluster_logsize``  log of the number of captions in the nearest cluster,
* ``<space>_pc0 .. pc15``      coordinates on the first ``num_components`` principal components.

The k-means centres and the PCA are fitted on one fixed random sample of the corpus
(``typicality_sample`` rows, the same rows for every space), then every row is assigned in
streamed blocks. scikit-learn's MiniBatchKMeans and PCA do the fitting (fixed seeds); the fitted
space is kept as plain arrays so it can be written and applied without scikit-learn.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from ..config import SelectionConfig
from ..utils.arrays import normalize_rows
from ..utils.memory import gather_rows, iter_blocks

SPACES = ("sbert", "sigtext", "sigimg")  # MiniLM text, SigLIP2 text, SigLIP2 SD-picture vector


def column_names(space: str, num_components: int) -> tuple[str, ...]:
    return (
        f"{space}_near_centroid",
        f"{space}_to_mean",
        f"{space}_cluster_logsize",
        *(f"{space}_pc{k}" for k in range(num_components)),
    )


def sample_rows(corpus_size: int, config: SelectionConfig) -> np.ndarray:
    """The rows the k-means and the PCA are fitted on (ascending, the same for every space)."""
    size = min(config.typicality_sample, corpus_size)
    rng = np.random.default_rng(config.typicality_seed)
    return np.sort(rng.choice(corpus_size, size, replace=False)).astype(np.int64)


@dataclass(frozen=True)
class TypicalitySpace:
    """A fitted space: unit centres ``[k, d]``, the unit mean ``[d]``, the PCA mean ``[d]`` and
    components ``[c, d]`` (all float32)."""

    centres: np.ndarray
    mean: np.ndarray
    pca_mean: np.ndarray
    components: np.ndarray

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "centres": self.centres,
            "mean": self.mean,
            "pca_mean": self.pca_mean,
            "components": self.components,
        }


def fit_space(sample: np.ndarray, config: SelectionConfig) -> TypicalitySpace:
    """Fit the k-means centres and the PCA on the sampled vectors ``[m, d]``."""
    unit = normalize_rows(sample, dtype=np.float32)
    kmeans = MiniBatchKMeans(
        n_clusters=config.num_clusters,
        batch_size=config.kmeans_batch_size,
        n_init=1,
        random_state=config.typicality_seed,
        max_iter=config.kmeans_max_iter,
    ).fit(unit)
    pca = PCA(config.num_components, random_state=config.typicality_seed).fit(unit)
    return TypicalitySpace(
        centres=normalize_rows(kmeans.cluster_centers_, dtype=np.float32),
        mean=normalize_rows(unit.mean(0, keepdims=True), dtype=np.float32)[0],
        pca_mean=pca.mean_.astype(np.float32),
        components=pca.components_.astype(np.float32),
    )


def assign_block(
    space: TypicalitySpace, block: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(near, label, to_mean, components)`` of a block ``[n, d]`` of vectors."""
    unit = normalize_rows(block, dtype=np.float32)
    similarity = unit @ space.centres.T
    near = similarity.max(1)
    label = similarity.argmax(1)
    to_mean = unit @ space.mean
    coordinates = (unit - space.pca_mean) @ space.components.T
    return near, label, to_mean, coordinates


def space_columns(
    space: TypicalitySpace, embedding: np.ndarray, name: str, config: SelectionConfig
) -> dict[str, np.ndarray]:
    """The 19 columns of ``name`` for every row of ``embedding`` (float32 each)."""
    size = len(embedding)
    near = np.empty(size, np.float32)
    label = np.empty(size, np.int32)
    to_mean = np.empty(size, np.float32)
    coordinates = np.empty((size, space.components.shape[0]), np.float32)
    for start, block in iter_blocks(embedding, config.chunk_rows, np.float32):
        stop = start + len(block)
        near[start:stop], label[start:stop], to_mean[start:stop], coordinates[start:stop] = (
            assign_block(space, block)
        )
    cluster_size = np.bincount(label, minlength=len(space.centres))
    columns = {
        f"{name}_near_centroid": near,
        f"{name}_to_mean": to_mean,
        f"{name}_cluster_logsize": np.log(cluster_size[label]).astype(np.float32),
    }
    for k in range(coordinates.shape[1]):
        columns[f"{name}_pc{k}"] = coordinates[:, k].copy()
    return columns


def typicality_columns(
    embeddings: Mapping[str, np.ndarray], config: SelectionConfig
) -> tuple[dict[str, np.ndarray], dict[str, TypicalitySpace]]:
    """Columns of every space in ``embeddings`` (a mapping name -> ``[N, d]`` array-like) and the
    fitted spaces. Every embedding has one row per caption."""
    sizes = {len(embedding) for embedding in embeddings.values()}
    if len(sizes) != 1:
        raise ValueError(f"The embeddings have different row counts: {sorted(sizes)}")
    rows = sample_rows(sizes.pop(), config)
    columns: dict[str, np.ndarray] = {}
    spaces: dict[str, TypicalitySpace] = {}
    for name, embedding in embeddings.items():
        sample = gather_rows(embedding, rows, config.chunk_rows, np.float32)
        spaces[name] = fit_space(sample, config)
        del sample
        columns.update(space_columns(spaces[name], embedding, name, config))
    return columns, spaces
