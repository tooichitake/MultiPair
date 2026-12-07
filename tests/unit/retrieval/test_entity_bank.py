"""The CLIP text bank of the entity vocabulary and the top-k retrieval of ViECap."""

from __future__ import annotations

import zlib

import numpy as np
import pytest
import torch

from caption_curation.data.viecap_vocabulary import PROMPT_TEMPLATES
from caption_curation.retrieval.entity_bank import (
    build_entity_bank,
    retrieval_probabilities,
    retrieve_entities,
)
from caption_curation.utils.integrity import IntegrityError
from fakes.vectors import unit_rows

TEMPLATES = ("a photo of a {}.", "a drawing of the {}.", "{}")
NAMES = ("cat", "air conditioner", "dog", "table", "tv")


class FakeEncoder:
    """A deterministic projected-CLIP stand-in: the vector of a text depends on its characters."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def __call__(self, texts) -> np.ndarray:
        self.batches.append(len(texts))
        return np.stack(
            [
                3.0 * np.random.default_rng(zlib.crc32(text.encode())).normal(size=512)
                for text in texts
            ]
        )


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def test_the_ensemble_bank_averages_the_unit_template_vectors() -> None:
    encoder = FakeEncoder()
    bank = build_entity_bank(encoder, NAMES, TEMPLATES)
    assert bank.shape == (5, 512) and bank.dtype == np.float32
    assert np.allclose(np.linalg.norm(bank, axis=1), 1.0, atol=1e-6)
    expected = unit(
        np.mean([unit(FakeEncoder()([t.format("air conditioner")])) for t in TEMPLATES], axis=0)
    )
    assert np.allclose(bank[1], expected[0], atol=1e-6)


def test_the_bank_is_the_release_ensemble_of_the_seven_templates() -> None:
    """The arithmetic of ``generating_prompt_ensemble.py``: per name the unit vector of each of the
    seven templates, their mean, the mean scaled to unit length."""
    assert len(PROMPT_TEMPLATES) == 7
    bank = build_entity_bank(FakeEncoder(), NAMES, PROMPT_TEMPLATES)
    for row, name in enumerate(NAMES):
        texts = [template.format(name) for template in PROMPT_TEMPLATES]
        class_embeddings = torch.as_tensor(FakeEncoder()(texts)).float()
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        class_embedding = class_embeddings.mean(dim=0)
        class_embedding /= class_embedding.norm()
        np.testing.assert_allclose(bank[row], class_embedding.numpy(), atol=1e-6)


def test_the_encoder_gets_bounded_batches_of_whole_names() -> None:
    encoder = FakeEncoder()
    bank = build_entity_bank(encoder, NAMES, TEMPLATES, batch_size=7)
    assert encoder.batches == [6, 6, 3]  # two names (six texts), two names, one name
    assert np.allclose(bank, build_entity_bank(FakeEncoder(), NAMES, TEMPLATES))


def test_a_bank_needs_names_and_templates() -> None:
    with pytest.raises(IntegrityError):
        build_entity_bank(FakeEncoder(), (), TEMPLATES)
    with pytest.raises(IntegrityError):
        build_entity_bank(FakeEncoder(), NAMES, ())


def test_probabilities_are_a_softmax_over_the_whole_vocabulary() -> None:
    bank = unit_rows(40, seed=0)
    images = 10 * np.random.default_rng(1).normal(size=(6, 512)).astype(np.float32)  # not unit
    probabilities = retrieval_probabilities(images, bank, temperature=0.01)
    assert probabilities.shape == (6, 40) and probabilities.dtype == torch.float32
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(6), atol=1e-5)
    logits = unit(images).astype(np.float64) @ bank.astype(np.float64).T / 0.01
    expected = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(probabilities.numpy(), expected, atol=1e-4)


def test_retrieval_takes_the_top_k_above_the_threshold_most_probable_first() -> None:
    bank = unit_rows(40, seed=0)
    rng = np.random.default_rng(2)
    # an image between classes 7, 3 and 21, nearer to 7, and a random one
    close = unit(1.0 * bank[7] + 0.9 * bank[3] + 0.5 * bank[21])
    images = np.stack([close, rng.normal(size=512)]).astype(np.float32)
    probabilities = retrieval_probabilities(images, bank, temperature=0.01).numpy()
    order = np.argsort(-probabilities[0])[:3]
    assert order.tolist() == [7, 3, 21]
    found = retrieve_entities(images, bank, top_k=3, temperature=0.01, threshold=0.0)
    assert found[0] == [7, 3, 21] and len(found[1]) == 3
    assert found[1] == np.argsort(-probabilities[1])[:3].tolist()
    # a threshold between the second and the third probability keeps two entities
    cut = float((probabilities[0, 3] + probabilities[0, 21]) / 2)
    assert retrieve_entities(images, bank, top_k=3, temperature=0.01, threshold=cut)[0] == [7, 3]
    assert retrieve_entities(images, bank, top_k=2, temperature=0.01, threshold=0.0)[0] == [7, 3]
    # nothing above 0.99 for a diffuse image: an empty list, not an error
    assert retrieve_entities(images[1:], bank, top_k=3, temperature=0.01, threshold=0.99) == [[]]


def test_torch_and_numpy_inputs_give_the_same_entities() -> None:
    bank = unit_rows(2, seed=0)
    image = np.random.default_rng(3).normal(size=(4, 512)).astype(np.float32)
    kwargs = {"top_k": 5, "temperature": 0.01, "threshold": 0.0}
    from_numpy = retrieve_entities(image, bank, **kwargs)
    assert from_numpy == retrieve_entities(
        torch.from_numpy(image), torch.from_numpy(bank), **kwargs
    )
    assert all(len(row) == 2 for row in from_numpy)  # k is cut to the vocabulary size


def reference_retrieval(image, bank, *, top_k, temperature, threshold):
    """Eq. 3 of the ViECap paper in float64 numpy: softmax of cosine / tau over the whole
    vocabulary, the top k, those at or above the threshold."""
    image = image / np.linalg.norm(image, axis=1, keepdims=True)
    logits = (image @ bank.T) / temperature
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    found = []
    for row in probability:
        order = np.argsort(-row)[:top_k]
        found.append([int(index) for index in order if row[index] >= threshold])
    return found


@pytest.mark.parametrize("threshold", [0.05, 0.15, 0.3])
def test_retrieval_is_the_thresholded_top_k_of_the_softmax_over_the_whole_vocabulary(threshold):
    bank = unit_rows(50, seed=1)
    images = 7.0 * unit_rows(8, seed=2)  # any scale: the cosine is read
    # a temperature that spreads the probabilities of random vectors over a few entries
    kwargs = {"top_k": 3, "temperature": 0.05, "threshold": threshold}
    got = retrieve_entities(torch.as_tensor(images), torch.as_tensor(bank), **kwargs)
    assert got == reference_retrieval(images, bank, **kwargs)
    assert all(len(found) <= 3 for found in got)


def test_a_class_at_exactly_the_threshold_is_kept_as_in_the_release() -> None:
    """``retrieval_categories.py`` stops at the first probability below the threshold."""
    bank = torch.eye(512)[:4]
    image = torch.zeros(1, 512)
    image[0, :4] = 1.0  # four equal classes: every probability is exactly 0.25
    kept = retrieve_entities(image, bank, top_k=3, temperature=0.01, threshold=0.25)
    assert len(kept[0]) == 3  # 0.25 >= 0.25
    assert retrieve_entities(image, bank, top_k=3, temperature=0.01, threshold=0.2501) == [[]]
