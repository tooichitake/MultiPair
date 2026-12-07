"""The ViECap model: size, the loss on the caption tokens only, packing, the checkpoint state and
a decode at full size."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from caption_curation.config.viecap import ViecapModelConfig
from caption_curation.data.viecap_text import Gpt2Tokenizer, PromptPieces
from caption_curation.models.viecap import ViecapModel, gpt2_config
from caption_curation.training.viecap_decoder import EntityVocabulary, ViecapDecoder
from fakes.vectors import features, unit_rows
from fakes.viecap_model import TINY, decode, tiny_model, toy_batch

GPT2_SNAPSHOT = (
    Path(__file__).parents[3]
    / "models/huggingface/models--openai-community--gpt2/snapshots"
    / "607a30d783dfa663caf39e06633721c8d4cfcd7e"
)


def projector_parameters(config: ViecapModelConfig) -> int:
    """The size of the mapping network from its definition: the linear spread of the vector over
    L tokens, L constants, and per layer attention (queries and keys and values without bias, the
    projection with one), the ReLU MLP and two LayerNorms; no final LayerNorm."""
    width, tokens, ratio = config.width, config.prefix_tokens, config.projector_mlp_ratio
    layer = (4 * width * width + width) + (2 * ratio * width * width + ratio * width + width)
    return (
        config.clip_dim * tokens * width
        + tokens * width  # bias of the linear layer
        + tokens * width  # the constants
        + config.projector_layers * (layer + 4 * width)
    )


def test_the_full_size_model_has_the_registered_number_of_parameters() -> None:
    model = ViecapModel(ViecapModelConfig(), GPT2LMHeadModel(GPT2Config()))
    counts = model.parameter_counts()
    assert counts["language_model"] == 124_439_808  # GPT-2 base, the head tied to the embedding
    assert counts["projector"] == projector_parameters(ViecapModelConfig()) == 41_745_408
    assert counts["total"] == counts["projector"] + counts["language_model"]
    assert 166_000_000 <= counts["total"] <= 185_000_000


def test_the_tiny_projector_has_the_size_of_its_definition() -> None:
    counts = tiny_model().parameter_counts()
    assert counts["projector"] == projector_parameters(TINY)


def test_the_soft_prompt_has_one_vector_per_prefix_token_and_ignores_the_scale_of_the_input() -> (
    None
):
    model = tiny_model()
    vectors = torch.as_tensor(10.0 * unit_rows(2, seed=5))
    soft = model.soft_prompt(vectors)
    assert soft.shape == (2, TINY.prefix_tokens, TINY.width)
    assert torch.allclose(soft, model.soft_prompt(vectors / 10.0), atol=1e-5)


def packed_reference_loss(model: ViecapModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The loss from first principles: every row is [soft prompt; prompt; caption] without
    padding in the middle, the labels are -100 except on the caption, Hugging Face shifts them."""
    language_model = model.language_model
    wte = language_model.transformer.wte
    soft = model.soft_prompt(batch["image_global"])
    rows, labels = [], []
    for row in range(len(soft)):
        prompt = batch["prompt_ids"][row][batch["prompt_mask"][row]]
        caption = batch["caption_ids"][row][batch["caption_mask"][row]]
        rows.append(torch.cat([soft[row], wte(prompt), wte(caption)]))
        prefix = torch.full((len(soft[row]) + len(prompt),), -100)
        labels.append(torch.cat([prefix, caption]))
    longest = max(len(row) for row in rows)
    embedded = torch.stack(
        [torch.nn.functional.pad(row, (0, 0, 0, longest - len(row))) for row in rows]
    )
    target = torch.stack(
        [torch.nn.functional.pad(label, (0, longest - len(label)), value=-100) for label in labels]
    )
    return language_model(inputs_embeds=embedded, labels=target).loss


def test_the_loss_is_the_token_mean_over_the_caption_positions_only() -> None:
    model = tiny_model()
    batch = toy_batch()
    with torch.no_grad():
        loss = model.forward_loss(batch)
        expected = packed_reference_loss(model, batch)
    assert loss.shape == () and torch.allclose(loss, expected, atol=1e-5, rtol=1e-5)


def test_the_loss_ignores_padding_and_the_amount_of_padding() -> None:
    model = tiny_model()
    batch = toy_batch()
    with torch.no_grad():
        loss = model.forward_loss(batch)
        # whatever stands under a false mask is not read ...
        garbage = {name: tensor.clone() for name, tensor in batch.items()}
        garbage["prompt_ids"][~batch["prompt_mask"]] = 13
        garbage["caption_ids"][~batch["caption_mask"]] = 5
        assert torch.allclose(model.forward_loss(garbage), loss, atol=1e-6)
        # ... and more padding columns change nothing
        wider = dict(garbage)
        wider["prompt_ids"] = torch.cat([garbage["prompt_ids"], torch.full((4, 3), 11)], dim=1)
        wider["prompt_mask"] = torch.cat([batch["prompt_mask"], torch.zeros(4, 3).bool()], dim=1)
        wider["caption_ids"] = torch.cat([garbage["caption_ids"], torch.full((4, 2), 9)], dim=1)
        wider["caption_mask"] = torch.cat([batch["caption_mask"], torch.zeros(4, 2).bool()], dim=1)
        assert torch.allclose(model.forward_loss(wider), loss, atol=1e-6)


def test_the_loss_reads_the_image_the_prompt_and_the_caption() -> None:
    model = tiny_model()
    batch = toy_batch()
    with torch.no_grad():
        loss = model.forward_loss(batch).item()
        other_image = dict(batch, image_global=torch.as_tensor(unit_rows(4, seed=9)))
        assert abs(model.forward_loss(other_image).item() - loss) > 1e-4
        other_prompt = {name: tensor.clone() for name, tensor in batch.items()}
        other_prompt["prompt_ids"][:, 0] = 25  # the first prompt token of every row
        assert abs(model.forward_loss(other_prompt).item() - loss) > 1e-4


def test_the_token_losses_are_zero_outside_the_caption_and_the_loss_is_their_token_mean() -> None:
    model = tiny_model()
    batch = toy_batch()
    columns = ("image_global", "prompt_ids", "prompt_mask", "caption_ids", "caption_mask")
    with torch.no_grad():
        nll = model(*(batch[name] for name in columns))
        assert nll.shape == batch["caption_ids"].shape
        assert (nll[~batch["caption_mask"]] == 0).all() and (nll[batch["caption_mask"]] > 0).all()
        mean = nll.sum() / batch["caption_mask"].sum()
        assert torch.allclose(model.forward_loss(batch), mean, atol=1e-6)


def test_every_parameter_receives_a_gradient() -> None:
    model = tiny_model().train()
    model.forward_loss(toy_batch()).backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert missing == []
    assert model.projector.linear.weight.grad.abs().sum() > 0
    assert model.projector.prefix_const.grad.abs().sum() > 0


def test_the_loss_runs_under_bf16_autocast_and_stays_close() -> None:
    model = tiny_model()
    batch = toy_batch()
    with torch.no_grad():
        exact = model.forward_loss(batch)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            reduced = model.forward_loss(batch)
    assert reduced.dtype == torch.float32
    assert torch.allclose(reduced, exact, rtol=0.1)


def test_a_config_that_does_not_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="divisible by heads"):
        ViecapModelConfig(width=30, heads=4)
    with pytest.raises(ValueError, match="architecture"):
        ViecapModel(TINY, GPT2LMHeadModel(gpt2_config(dataclasses.replace(TINY, depth=1))))


def test_the_state_loads_into_a_blank_model_and_holds_the_two_networks_only() -> None:
    model = tiny_model()
    state = model.state_dict()
    assert {name.split(".")[0] for name in state} == {"projector", "language_model"}
    assert not list(model.buffers())
    blank = ViecapModel(ViecapModelConfig(**dataclasses.asdict(TINY)))  # as a frozen fit loads
    blank.load_state_dict(state)
    blank.eval()
    batch = toy_batch()
    with torch.no_grad():
        assert torch.equal(blank.forward_loss(batch), model.forward_loss(batch))


@pytest.mark.skipif(not GPT2_SNAPSHOT.is_dir(), reason="the pinned GPT-2 snapshot is not on disk")
def test_the_pinned_gpt2_snapshot_loads_into_the_model_and_decodes_at_full_size() -> None:
    from transformers import AutoTokenizer

    config = ViecapModelConfig()
    tokenizer = AutoTokenizer.from_pretrained(str(GPT2_SNAPSHOT), local_files_only=True)
    assert len(tokenizer) == config.vocab_size
    assert (tokenizer.encode(".")[-1], tokenizer.encode(" .")[-1]) == (13, 764)  # the stop tokens
    stock = GPT2LMHeadModel.from_pretrained(
        str(GPT2_SNAPSHOT), local_files_only=True, dtype=torch.float32
    ).eval()
    model = ViecapModel.pretrained(config, GPT2_SNAPSHOT).eval()
    ids = torch.tensor([tokenizer.encode(" a woman in a room with a cat")])
    with torch.no_grad():
        assert torch.equal(model.language_model(ids).logits, stock(ids).logits)
    assert 166_000_000 <= model.parameter_counts()["total"] <= 185_000_000

    release = Gpt2Tokenizer(GPT2_SNAPSHOT)
    assert release.stop_ids == (13, 764)
    pieces = PromptPieces.build(release, [f"e{index}" for index in range(80)])
    decoder = ViecapDecoder.build(
        {"coco80": EntityVocabulary(torch.as_tensor(unit_rows(80, seed=1)), pieces)},
        release.decode,
        release.stop_ids,
        model=config,
        device="cpu",
    )
    records = decode(
        model,
        decoder=decoder,
        image_global=features(2),
        image_ids=["a", "b"],
        beam_size=2,
        max_length=4,
        batch_size=2,
    )
    assert [row["image_id"] for row in records] == ["a", "b"]
    assert all(
        1 <= len(row["token_ids"]) <= 4 and np.isfinite(row["log_probability"]) for row in records
    )
