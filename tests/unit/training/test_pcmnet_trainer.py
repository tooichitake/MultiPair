"""PCM-Net on the CPU: vocabulary and tag assets, checkpoints that resume bit for bit and refuse
corruption."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from caption_curation.config import PcmnetConfig
from caption_curation.models.pcmnet import PcmnetModelConfig
from caption_curation.training.pcmnet_trainer import PcmnetTrainer
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.rng import set_seed
from fakes.models import CONFIG, batch, small_model

RECIPE = PcmnetConfig(warmup_steps=10, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8)


def trainer(tags: torch.Tensor) -> PcmnetTrainer:
    set_seed(5)
    return PcmnetTrainer(
        small_model(tags),
        seed=5,
        total_steps=10,
        recipe=RECIPE,
        precision="fp32",
        identity={},
    )


def test_a_checkpoint_resumes_bit_for_bit_and_the_tags_stay_the_models_own(tmp_path: Path) -> None:
    tags = torch.nn.functional.normalize(torch.randn(20, 512), dim=1)
    original = tags.clone()
    first = trainer(tags)
    first.train_step(batch(1))
    first.save(tmp_path / "step.pt", extra={"keep": True})
    continued = [first.train_step(batch(step)).loss for step in (2, 3)]
    assert torch.equal(tags, original)  # the model trains on its own copy of the tags

    resumed = trainer(tags)
    sidecar = resumed.load(tmp_path / "step.pt")
    assert sidecar["sha256"] == hashlib.sha256((tmp_path / "step.pt").read_bytes()).hexdigest()
    assert resumed.step == 1 and resumed.cursor == 2
    assert [resumed.train_step(batch(step)).loss for step in (2, 3)] == continued


def test_the_weights_file_rebuilds_the_model(tmp_path: Path) -> None:
    from caption_curation.models.checkpoint import restore_model_state
    from caption_curation.training.checkpoints import read_checkpoint

    tags = torch.nn.functional.normalize(torch.randn(20, 512), dim=1)
    first = trainer(tags)
    for step in (1, 2):
        first.train_step(batch(step))
    sidecar = first.save_weights(tmp_path / "window-02.weights.pt", window=2)
    assert (sidecar["window"], sidecar["step"], sidecar["seed"]) == (2, 2, 5)
    state = read_checkpoint(
        tmp_path / "window-02.weights.pt", sidecar["sha256"], what="weights", repair="none"
    )
    assert state["kind"] == "weights" and state["captioner"] == "pcmnet"
    assert not {"optimizer", "scheduler", "rng", "cursor"} & state.keys()  # the model alone
    other = small_model(tags)
    restore_model_state(other, state)  # what a frozen model is built from
    assert all(
        torch.equal(p, q) for p, q in zip(first.model.parameters(), other.parameters(), strict=True)
    )


def test_a_float16_feature_batch_trains_like_the_float32_values_of_its_rows() -> None:
    """The feature maps are stored as float16 (2026-11-04); the batch is converted to float32 on
    its way to the model (``to_device``), so the loss and the update are those of the rounded rows
    read as float32."""
    from caption_curation.data.prefetch import to_device

    tags = torch.nn.functional.normalize(torch.randn(20, 512), dim=1)
    half = batch(1)
    for key in ("image_patches", "image_global"):
        half[key] = half[key].to(torch.float16)
    rounded = {
        key: value.float() if key.startswith("image_") else value for key, value in half.items()
    }
    assert half["image_patches"].dtype == torch.float16
    assert rounded["image_patches"].dtype == torch.float32
    first = trainer(tags)  # each trainer seeds the dropout streams when it is built
    first_loss = first.train_step(to_device(half, "cpu")).loss
    second = trainer(tags)
    assert first_loss == second.train_step(rounded).loss
    updated = dict(second.model.named_parameters())
    for name, parameter in first.model.named_parameters():
        assert torch.equal(parameter, updated[name]), name
    model = small_model(tags).eval()
    with torch.no_grad():
        assert torch.equal(model.forward_loss(to_device(half, "cpu")), model.forward_loss(rounded))


def test_the_config_of_a_checkpoint_rebuilds_the_model_config() -> None:
    assert PcmnetModelConfig.from_checkpoint(asdict(CONFIG)) == CONFIG


@pytest.mark.parametrize(
    ("precision", "message"),
    [
        ("bf16", "need CUDA"),
        ("fp16", "Unknown training precision fp16"),  # the base check comes first, on the CPU too
        ("fp8", "Unknown training precision fp8"),
    ],
)
def test_autocast_precision_needs_cuda_and_a_known_name(precision: str, message: str) -> None:
    """User decision 2026-11-08: "bf16" autocast is CUDA-only, unknown names (also the dropped
    "fp16") are refused, and an unknown name is reported as unknown, not as a missing GPU."""
    tags = torch.randn(20, 512)
    with pytest.raises(IntegrityError, match=message):
        PcmnetTrainer(
            small_model(tags),
            seed=5,
            total_steps=10,
            recipe=RECIPE,
            precision=precision,
        )


def test_the_bf16_trainer_builds_fused_adam_and_compiles_the_forward_once(monkeypatch) -> None:
    """The production step ("bf16", CUDA only) is judged on a GPU by the loss level of
    ``tests/gpu/test_reduced_precision.py``; that band does not say which step ran. Here, without a
    GPU: the optimizer is fused Adam, and the forward goes through ``torch.compile`` in the
    "reduce-overhead" mode (CUDA graphs) exactly once."""
    from caption_curation.models.pcmnet import PCMNet
    from caption_curation.training import pcmnet_trainer as trainer_module

    monkeypatch.setattr(PCMNet, "device", property(lambda self: torch.device("cuda")))
    tags = torch.nn.functional.normalize(torch.randn(20, 512), dim=1)
    compiled: list[dict] = []
    monkeypatch.setattr(torch, "compile", lambda function, **options: compiled.append(options))
    monkeypatch.setattr(trainer_module, "limit_compile_workers", lambda: None)
    monkeypatch.setattr(trainer_module, "toolchain_environment", dict)
    previous = torch._functorch.config.backward_pass_autocast
    monkeypatch.setattr(torch._functorch.config, "backward_pass_autocast", previous)
    bf16 = PcmnetTrainer(
        small_model(tags),
        seed=5,
        total_steps=10,
        recipe=RECIPE,
        precision="bf16",
    )
    assert bf16.optimizer.defaults["fused"] is True
    assert not compiled
    bf16._compile_forward()
    bf16._compile_forward()
    assert compiled == [{"mode": "reduce-overhead"}] and bf16._compiled
    assert torch._functorch.config.backward_pass_autocast == "off"  # the backward is not autocast
    assert trainer(tags).optimizer.defaults["fused"] is None  # fp32: plain Adam, no compile
