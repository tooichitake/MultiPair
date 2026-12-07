"""The label: SigLIP2 cosine(caption, render) - cosine(caption, SD picture)."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.selection.pilot import cosine_rows, gain_labels
from caption_curation.utils.integrity import IntegrityError


def test_the_gain_is_the_cosine_to_the_render_minus_the_cosine_to_the_sd_picture() -> None:
    caption = np.array([[1.0, 0.0], [0.0, 1.0]])
    sd = np.array([[0.0, 1.0], [0.0, 3.0]])  # orthogonal to caption 0, identical to caption 1
    render = np.array([[2.0, 0.0], [1.0, 1.0]])  # identical to caption 0, 45 degrees from caption 1
    labels = gain_labels(caption, sd, render)
    np.testing.assert_allclose(labels.fit_sd, [0.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(labels.fit_render, [1.0, np.sqrt(0.5)], rtol=1e-6)
    np.testing.assert_allclose(labels.gain, [1.0, np.sqrt(0.5) - 1.0], rtol=1e-6)
    assert labels.gain.dtype == np.float32


def test_the_cosine_ignores_the_length_of_the_vectors() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(30, 8)), rng.normal(size=(30, 8))
    np.testing.assert_allclose(
        cosine_rows(a, b), cosine_rows(5.0 * a, 0.1 * b), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(cosine_rows(a, a), np.ones(30), rtol=1e-6)


def test_blocks_do_not_change_the_result() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(101, 6)), rng.normal(size=(101, 6))
    assert (cosine_rows(a, b, chunk_rows=7) == cosine_rows(a, b, chunk_rows=1_000)).all()


def test_a_zero_vector_stops_with_a_repair_hint() -> None:
    caption = np.array([[1.0, 0.0], [1.0, 1.0]])
    render = np.array([[1.0, 0.0], [0.0, 0.0]])  # a failed encoder run
    with pytest.raises(IntegrityError, match="not finite"):
        gain_labels(caption, caption, render)


def test_row_counts_must_agree() -> None:
    with pytest.raises(IntegrityError, match="rows"):
        cosine_rows(np.ones((3, 2)), np.ones((4, 2)))
