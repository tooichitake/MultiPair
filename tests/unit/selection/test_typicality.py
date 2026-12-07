"""Typicality columns: k-means isolation, cosine to the mean, cluster size, principal components."""

from __future__ import annotations

import dataclasses

import numpy as np

from caption_curation.config import SelectionConfig
from caption_curation.selection import typicality as ty
from fakes.selection_inputs import small_config


def blobs(per_blob: tuple[int, ...] = (60, 40, 20), dim: int = 8, seed: int = 0):
    """Tight, well separated clusters around orthogonal directions."""
    rng = np.random.default_rng(seed)
    centres = np.eye(dim)[: len(per_blob)] * 5.0
    parts = [c + 0.1 * rng.normal(size=(n, dim)) for c, n in zip(centres, per_blob, strict=True)]
    return np.concatenate(parts).astype(np.float32), np.repeat(range(len(per_blob)), per_blob)


def test_column_names_have_the_19_columns_of_a_space() -> None:
    names = ty.column_names("sigtext", 16)
    assert len(names) == 19
    assert names[:3] == ("sigtext_near_centroid", "sigtext_to_mean", "sigtext_cluster_logsize")
    assert names[-1] == "sigtext_pc15"


def test_the_sample_is_sorted_reproducible_and_capped_by_the_corpus() -> None:
    config = SelectionConfig(typicality_sample=500)
    rows = ty.sample_rows(10_000, config)
    assert len(rows) == 500 and (np.diff(rows) > 0).all()
    assert (rows == ty.sample_rows(10_000, config)).all()
    assert len(ty.sample_rows(300, config)) == 300  # a small corpus is used whole
    expected = np.sort(np.random.default_rng(0).choice(542_401, 100_000, replace=False))
    assert (ty.sample_rows(542_401, SelectionConfig()) == expected).all()  # the study's sample


def test_kmeans_recovers_separated_blobs_and_their_sizes() -> None:
    vectors, labels = blobs()
    config = small_config(num_clusters=3, num_components=2, typicality_sample=120)
    columns, spaces = ty.typicality_columns({"x": vectors}, config)
    assert set(columns) == set(ty.column_names("x", 2))
    assert (columns["x_near_centroid"] > 0.99).all()  # every vector sits on a centre
    size = np.bincount(labels)
    np.testing.assert_allclose(columns["x_cluster_logsize"], np.log(size[labels]), rtol=1e-6)
    assert spaces["x"].centres.shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(spaces["x"].centres, axis=1), 1.0, rtol=1e-5)


def test_an_outlier_is_less_typical_than_the_members_of_a_cluster() -> None:
    vectors, _ = blobs()
    outlier = -np.ones((1, 8), np.float32)
    config = small_config(num_clusters=3, num_components=2, typicality_sample=121)
    columns, _ = ty.typicality_columns({"x": np.concatenate([vectors, outlier])}, config)
    assert columns["x_near_centroid"][-1] < columns["x_near_centroid"][:-1].min()


def test_cosine_to_the_mean_is_the_dot_product_with_the_unit_mean_vector() -> None:
    vectors, _ = blobs()
    config = small_config(num_clusters=3, num_components=2, typicality_sample=120)
    columns, _ = ty.typicality_columns({"x": vectors}, config)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = unit.mean(0)
    np.testing.assert_allclose(
        columns["x_to_mean"], unit @ (mean / np.linalg.norm(mean)), atol=1e-5
    )


def test_principal_components_are_orthonormal_and_ordered_by_variance() -> None:
    vectors, _ = blobs()
    config = small_config(num_clusters=3, num_components=4, typicality_sample=120)
    columns, spaces = ty.typicality_columns({"x": vectors}, config)
    components = spaces["x"].components
    np.testing.assert_allclose(components @ components.T, np.eye(4), atol=1e-5)
    variance = [columns[f"x_pc{k}"].var() for k in range(4)]
    assert variance == sorted(variance, reverse=True)


def test_blocks_do_not_change_the_columns() -> None:
    vectors, _ = blobs()
    config = small_config(num_clusters=3, num_components=2, typicality_sample=120, chunk_rows=1_000)
    whole, _ = ty.typicality_columns({"x": vectors}, config)
    parts, _ = ty.typicality_columns({"x": vectors}, dataclasses.replace(config, chunk_rows=13))
    for name in whole:
        np.testing.assert_allclose(whole[name], parts[name], rtol=1e-5, atol=1e-6)


def test_fitting_twice_gives_the_same_centres() -> None:
    vectors, _ = blobs()
    config = small_config(num_clusters=3, num_components=2)
    first, second = ty.fit_space(vectors, config), ty.fit_space(vectors, config)
    assert (first.centres == second.centres).all() and (first.components == second.components).all()
