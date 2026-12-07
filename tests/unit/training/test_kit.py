"""The recipe hash of a fit: every field of a captioner's recipe is classified as entering the hash
or not, so that a new field cannot stay out of it unnoticed."""

from __future__ import annotations

import dataclasses
from dataclasses import replace

import pytest

from caption_curation.config import PcmnetConfig, ViecapConfig
from caption_curation.config.captioner import CaptionerRecipe
from caption_curation.config.viecap import RetrievalEntry
from caption_curation.training.kit import recipe_hash

# What decides the weights of a fit (enters the recipe hash) and what only decides how a finished
# model is decoded or how the batches are read (does not). A field added to a recipe has to be put
# in one of the two sets here: the first test fails until it is.
ENTERS = {
    PcmnetConfig: {"batch_size", "warmup_steps", "adam_beta1", "adam_beta2", "adam_epsilon"},
    ViecapConfig: {
        "batch_size",
        "warmup_steps",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "learning_rate",
        "weight_decay",
        "gpt2_repo",
        "gpt2_revision",
        "model",
        "mask_probability",
        "max_entities",
    },
}
STAYS_OUT = {
    PcmnetConfig: {
        "beam_size",
        "max_length",
        "decode_batch_size",
    },
    ViecapConfig: {
        "beam_size",
        "max_length",
        "decode_batch_size",
        "retrieval",
        "retrieval_top_k",
        "retrieval_temperature",
        "vocabulary_directory",
    },
}
RECIPES = (PcmnetConfig, ViecapConfig)


def altered(recipe: CaptionerRecipe, name: str) -> CaptionerRecipe:
    """The recipe with field ``name`` set to another valid value."""
    value = getattr(recipe, name)
    if name == "model":
        other = replace(value, prefix_tokens=value.prefix_tokens + 1)
    elif name == "retrieval":
        other = {"coco": RetrievalEntry("vgoi", 0.1, "beam")}
    elif isinstance(value, str):
        other = value + "x"
    elif isinstance(value, int):
        other = value + 1
    else:
        other = value * 0.9 if value else 0.1  # a float: valid when it shrinks, or when 0 grows
    return replace(recipe, **{name: other})


@pytest.mark.parametrize("recipe_class", RECIPES, ids=lambda c: c.__name__)
def test_every_field_of_a_recipe_is_classified_once(recipe_class: type[CaptionerRecipe]) -> None:
    fields = {field.name for field in dataclasses.fields(recipe_class)}
    assert ENTERS[recipe_class] | STAYS_OUT[recipe_class] == fields
    assert not ENTERS[recipe_class] & STAYS_OUT[recipe_class]
    assert set(recipe_class.outside_identity) == STAYS_OUT[recipe_class]
    assert {"batch_size", "beam_size", "decode_batch_size"} <= fields  # the shared eight


@pytest.mark.parametrize("recipe_class", RECIPES, ids=lambda c: c.__name__)
def test_the_hash_changes_with_exactly_the_fields_that_enter_it(
    recipe_class: type[CaptionerRecipe],
) -> None:
    recipe = recipe_class()
    base = recipe_hash(recipe, captioner="x", seed=1, precision="bf16")
    for name in sorted(ENTERS[recipe_class] | STAYS_OUT[recipe_class]):
        changed = recipe_hash(altered(recipe, name), captioner="x", seed=1, precision="bf16")
        assert (changed != base) == (name in ENTERS[recipe_class]), name


def test_the_hash_also_follows_the_captioner_the_seed_and_the_precision() -> None:
    recipe = PcmnetConfig()
    base = recipe_hash(recipe, captioner="pcmnet", seed=1234, precision="bf16")
    assert recipe_hash(recipe, captioner="pcmnet", seed=1234, precision="bf16") == base
    assert recipe_hash(recipe, captioner="viecap", seed=1234, precision="bf16") != base
    assert recipe_hash(recipe, captioner="pcmnet", seed=1235, precision="bf16") != base
    assert recipe_hash(recipe, captioner="pcmnet", seed=1234, precision="fp32") != base


def test_the_pairs_digest_is_the_sha256_of_the_columns_and_the_weights() -> None:
    import hashlib

    import numpy as np

    from caption_curation.training.kit import pairs_digest
    from fakes.fit import toy_pairs

    pairs = toy_pairs()
    weights = np.linspace(0.0, 1.0, len(pairs))
    expected = hashlib.sha256(pairs.caption_row.tobytes() + pairs.image_row.tobytes())
    assert pairs_digest(pairs) == expected.hexdigest()
    expected.update(weights.tobytes())
    assert pairs_digest(pairs, weights) == expected.hexdigest()
    assert pairs_digest(pairs, weights[::-1]) != pairs_digest(pairs, weights)
