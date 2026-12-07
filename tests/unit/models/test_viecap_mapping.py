"""The mapping network against a verbatim copy of the release's ``MappingNetwork`` and
``Transformer`` (``fakes.viecap_release``): the same weights give the same output."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from caption_curation.config.viecap import ViecapModelConfig
from caption_curation.models.viecap_mapping import MappingNetwork
from fakes import viecap_release
from fakes.vectors import unit_rows
from fakes.viecap_model import TINY

FULL = ViecapModelConfig()  # the release's: width 768, 10 tokens, 8 layers, 8 heads, ratio 2
SMALL = dataclasses.replace(TINY, width=64, heads=4, projector_heads=8, prefix_tokens=5)


def release_network(config: ViecapModelConfig):
    return viecap_release.MappingNetwork(
        config.prefix_tokens,
        config.clip_dim,
        config.prefix_tokens,
        config.width,
        config.projector_layers,
        config.projector_heads,
    ).eval()


@pytest.mark.parametrize("config", [FULL, SMALL, TINY], ids=["release-size", "small", "tiny"])
def test_the_release_weights_load_unchanged_and_give_the_same_soft_prompt(config) -> None:
    torch.manual_seed(0)
    release = release_network(config)
    ours = MappingNetwork(config).eval()
    assert [(n, p.shape) for n, p in ours.named_parameters()] == [
        (n, p.shape) for n, p in release.named_parameters()
    ]  # the same parameters in the same order: the release's names
    ours.load_state_dict(release.state_dict())  # strict
    images = torch.as_tensor(unit_rows(6, seed=1))
    with torch.no_grad():
        expected, found = release(images), ours(images)
    assert found.shape == (6, config.prefix_tokens, config.width)
    assert torch.allclose(found, expected, atol=1e-5, rtol=1e-5)
    assert (found - expected).abs().max() < 1e-5


def test_the_size_is_the_release_size() -> None:
    assert sum(p.numel() for p in MappingNetwork(FULL).parameters()) == 41_745_408
    assert sum(p.numel() for p in release_network(FULL).parameters()) == 41_745_408


def test_the_layers_have_the_bias_pattern_and_no_final_norm() -> None:
    names = [name for name, _ in MappingNetwork(TINY).named_parameters()]
    assert "transformer.layers.0.attn.to_queries.weight" in names
    assert "transformer.layers.0.attn.to_queries.bias" not in names
    assert "transformer.layers.0.attn.to_keys_values.bias" not in names
    assert "transformer.layers.0.attn.project.bias" in names
    assert "transformer.layers.0.mlp.fc1.bias" in names
    assert not [name for name in names if name.startswith("transformer.norm")]  # no final norm
    assert {name.split(".")[0] for name in names} == {"linear", "prefix_const", "transformer"}


def test_the_output_is_the_last_prefix_tokens_and_reads_the_image() -> None:
    torch.manual_seed(1)
    network = MappingNetwork(SMALL).eval()
    with torch.no_grad():
        first = network(torch.as_tensor(unit_rows(3, seed=2)))
        second = network(torch.as_tensor(unit_rows(3, seed=3)))
    assert first.shape == (3, SMALL.prefix_tokens, SMALL.width)
    assert (first - second).abs().max() > 1e-3
    # a row does not depend on the other rows of the batch
    with torch.no_grad():
        alone = network(torch.as_tensor(unit_rows(3, seed=2))[1:2])
    assert torch.allclose(alone[0], first[1], atol=1e-5)


def test_the_constants_start_as_a_standard_normal_and_the_layers_as_pytorch_does() -> None:
    torch.manual_seed(2)
    network = MappingNetwork(FULL)
    assert network.prefix_const.std().item() == pytest.approx(1.0, abs=0.1)
    layer = network.transformer.layers[0]
    bound = 1 / FULL.width**0.5  # nn.Linear: uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
    assert layer.attn.to_queries.weight.abs().max().item() <= bound + 1e-6
    assert torch.equal(layer.norm1.weight, torch.ones(FULL.width))
