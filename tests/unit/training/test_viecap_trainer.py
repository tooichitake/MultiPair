"""The ViECap trainer: the schedule, the step, the gradient norm and clipping, precision, the
checkpoint round trip and the contract with the generic checkpoint functions."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, replace

import pytest
import torch

from caption_curation.config.viecap import ViecapConfig
from caption_curation.training.checkpoints import (
    commit_checkpoint,
    read_checkpoint,
    update_best,
)
from caption_curation.training.trainer_base import StepEvent
from caption_curation.training.viecap_trainer import LinearWarmupDecay, ViecapTrainer
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import read_json
from fakes.viecap_fit import TINY_DROPOUT
from fakes.viecap_model import TINY, tiny_model, toy_batch


def make_trainer(
    model=None,
    *,
    total_steps: int = 8,
    warmup_steps: int = 3,
    learning_rate: float = 1e-3,
    precision: str = "fp32",
    seed: int = 1234,
    identity: dict | None = None,
    model_config=TINY,
) -> ViecapTrainer:
    viecap = replace(ViecapConfig(), learning_rate=learning_rate, warmup_steps=warmup_steps)
    return ViecapTrainer(
        model or tiny_model(model_config),
        viecap=viecap,
        precision=precision,
        total_steps=total_steps,
        seed=seed,
        device="cpu",
        identity=identity,
    )


def same_state(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


# --------------------------------------------------------------------------------------------------
# The schedule
# --------------------------------------------------------------------------------------------------


def test_the_learning_rate_rises_to_the_warm_up_and_falls_to_zero_at_the_last_step() -> None:
    schedule = LinearWarmupDecay(5000, 97632)
    assert schedule(0) == 0.0  # the first step runs at rate 0
    assert schedule(2500) == pytest.approx(0.5)
    assert schedule(5000) == 1.0  # the step after the warm-up runs at the full rate
    assert schedule(97631) == pytest.approx(1 / 92632)  # the last step of the budget
    assert schedule(97632) == 0.0  # the rate after the budget
    assert schedule(97632 + 10) == 0.0  # never negative


def test_the_schedule_is_the_one_of_get_linear_schedule_with_warmup() -> None:
    from transformers import get_linear_schedule_with_warmup

    for warmup, total in ((5000, 20000), (3, 8)):
        weight = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([weight], lr=2e-5)
        release = get_linear_schedule_with_warmup(optimizer, warmup, total)
        ours = LinearWarmupDecay(warmup, total)
        for step in range(total + 3):
            assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-5 * ours(step), abs=1e-18)
            optimizer.step()
            release.step()


def test_a_schedule_without_warm_up_or_with_a_warm_up_longer_than_the_budget_is_defined() -> None:
    assert LinearWarmupDecay(0, 10)(0) == 1.0 and LinearWarmupDecay(0, 10)(10) == 0.0
    long_warm_up = LinearWarmupDecay(10, 6)  # a budget inside the warm-up never decays
    assert long_warm_up(5) == 0.5 and long_warm_up(6) == pytest.approx(0.6)
    assert long_warm_up(10) == 0.0  # no division by zero past the warm-up


def test_the_trainer_steps_at_the_scheduled_rate_and_the_first_step_changes_nothing() -> None:
    trainer = make_trainer(total_steps=8, warmup_steps=3, learning_rate=1e-3)
    assert trainer.optimizer.param_groups[0]["lr"] == 0.0
    before = {name: tensor.clone() for name, tensor in trainer.model.state_dict().items()}
    batch = toy_batch()
    rates = []
    for number in range(8):
        stats = trainer.train_step(batch)
        rates.append(stats.learning_rate)
        if number == 0:
            assert same_state(before, trainer.model.state_dict())  # rate 0: no parameter moves
    expected = [0.0, 1 / 3, 2 / 3, 1.0, 0.8, 0.6, 0.4, 0.2]
    assert rates == pytest.approx([1e-3 * factor for factor in expected])
    assert trainer.optimizer.param_groups[0]["lr"] == 0.0  # after the last step
    assert not same_state(before, trainer.model.state_dict())


def test_the_optimizer_is_adamw_with_the_registered_settings_over_every_parameter() -> None:
    trainer = make_trainer()
    group = trainer.optimizer.param_groups[0]
    assert isinstance(trainer.optimizer, torch.optim.AdamW)
    assert (group["betas"], group["eps"], group["weight_decay"]) == ((0.9, 0.999), 1e-6, 0.0)
    assert group["initial_lr"] == 1e-3 and not group["fused"]  # fused only on CUDA
    assert len(group["params"]) == len(list(trainer.model.parameters()))


def release_adamw_steps(
    start: torch.Tensor, gradients: list[torch.Tensor], rates: list[float], *, betas, eps: float
) -> torch.Tensor:
    """The update of ``transformers.AdamW`` (4.19.2, the release's pin; the class is gone from
    transformers 5) with ``correct_bias=True`` and no weight decay, at the rate of each step: the
    moments, the bias correction folded into the step size, and epsilon added to the root of the
    uncorrected second moment."""
    weight = start.clone()
    exp_avg, exp_avg_sq = torch.zeros_like(weight), torch.zeros_like(weight)
    for step, (grad, rate) in enumerate(zip(gradients, rates, strict=True), start=1):
        exp_avg.mul_(betas[0]).add_(grad, alpha=1.0 - betas[0])
        exp_avg_sq.mul_(betas[1]).addcmul_(grad, grad, value=1.0 - betas[1])
        denom = exp_avg_sq.sqrt().add_(eps)
        step_size = rate * math.sqrt(1.0 - betas[1] ** step) / (1.0 - betas[0] ** step)
        weight.addcdiv_(exp_avg, denom, value=-step_size)
    return weight


def test_the_optimizer_update_is_the_release_adamw_update() -> None:
    """Torch's AdamW with the registered settings moves a weight like the release's optimizer under
    the schedule of the recipe (a warm-up from rate 0): torch scales epsilon with the bias
    correction of the second moment, which matters in the first steps only, where the rate is
    still about zero."""
    generator = torch.Generator().manual_seed(0)
    group = make_trainer().optimizer.param_groups[0]
    steps, warm_up = 1500, 1000
    rates = [2e-5 * min(1.0, step / warm_up) for step in range(steps)]  # step 0 runs at rate 0
    gradients = [0.05 * torch.randn(1000, generator=generator) for _ in range(steps)]
    start = torch.randn(1000, generator=generator)
    weight = torch.nn.Parameter(start.clone())
    optimizer = torch.optim.AdamW(
        [weight],
        lr=1.0,
        betas=group["betas"],
        eps=group["eps"],
        weight_decay=group["weight_decay"],
    )
    for grad, rate in zip(gradients, rates, strict=True):
        optimizer.param_groups[0]["lr"] = rate
        weight.grad = grad.clone()
        optimizer.step()
    expected = release_adamw_steps(start, gradients, rates, betas=(0.9, 0.999), eps=1e-6)
    moved = (expected - start).abs().max().item()
    assert moved > 1e-3  # the weights did move
    assert (weight.detach() - expected).abs().max().item() < 1e-3 * moved


def test_the_defaults_of_the_recipe_are_the_releases() -> None:
    recipe = ViecapConfig()
    assert (recipe.learning_rate, recipe.adam_beta1, recipe.adam_beta2) == (2e-5, 0.9, 0.999)
    assert (recipe.adam_epsilon, recipe.weight_decay, recipe.warmup_steps) == (1e-6, 0.0, 5000)
    assert recipe.batch_size == 80 and recipe.max_length == 64 and recipe.beam_size == 5


# --------------------------------------------------------------------------------------------------
# One step
# --------------------------------------------------------------------------------------------------


def test_a_step_reports_the_loss_and_the_gradient_norm() -> None:
    batch = toy_batch()
    reference = tiny_model()  # the same weights as the trainer's model, dropout 0
    loss = reference.forward_loss(batch)
    loss.backward()
    norm = math.sqrt(
        sum(float(p.grad.pow(2).sum()) for p in reference.parameters() if p.grad is not None)
    )
    stats = make_trainer().train_step(batch)
    assert isinstance(stats, StepEvent) and stats.step == 1 and stats.cursor == 4
    assert stats.loss == pytest.approx(float(loss.detach()), rel=1e-6)
    assert stats.gradient_norm == pytest.approx(norm, rel=1e-5)
    assert set(stats.record()) == {
        "step",
        "cursor",
        "loss",
        "learning_rate",
        "gradient_norm",
        "step_seconds",
    }


def test_the_gradient_is_not_clipped() -> None:
    trainer = make_trainer()
    stats = trainer.train_step(toy_batch())
    kept = math.sqrt(
        sum(float(p.grad.pow(2).sum()) for p in trainer.model.parameters() if p.grad is not None)
    )
    assert stats.gradient_norm > 1.0  # above the usual clipping threshold ...
    assert kept == pytest.approx(stats.gradient_norm, rel=1e-5)  # ... and what the step used


def test_a_fixed_batch_is_learned() -> None:
    trainer = make_trainer(total_steps=40, warmup_steps=3, learning_rate=3e-3)
    batch = toy_batch()
    losses = [trainer.train_step(batch).loss for _ in range(40)]
    assert losses[-1] < 0.5 * losses[0]
    assert trainer.cursor == 40 * 4 and trainer.physical_steps == 40


def test_a_non_finite_loss_stops_the_step_and_the_trainer(tmp_path) -> None:
    trainer = make_trainer()
    batch = toy_batch()
    batch["image_global"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        trainer.train_step(batch)
    assert trainer.step == 0
    with pytest.raises(RuntimeError, match="failed midway"):
        trainer.train_step(toy_batch())
    with pytest.raises(IntegrityError, match="partial"):
        trainer.save(tmp_path / "unused.pt")


def test_a_complete_budget_refuses_another_step() -> None:
    trainer = make_trainer(total_steps=2)
    for _ in range(2):
        trainer.train_step(toy_batch())
    with pytest.raises(RuntimeError, match="complete"):
        trainer.train_step(toy_batch())


@pytest.mark.parametrize(("precision", "autocast"), [("fp32", False), ("bf16", True)])
def test_bf16_autocasts_the_forward_pass_only_and_the_parameters_stay_fp32(
    precision: str, autocast: bool
) -> None:
    trainer = make_trainer(precision=precision)
    seen = []
    forward_loss = trainer.model.forward_loss

    def spy(batch):
        seen.append(torch.is_autocast_enabled("cpu"))
        return forward_loss(batch)

    trainer.model.forward_loss = spy
    try:
        trainer.train_step(toy_batch())
    except RuntimeError:  # some CPUs have no BF16 backward; the forward pass has been seen
        assert precision == "bf16"
    assert seen == [autocast]
    assert not torch.is_autocast_enabled("cpu")  # the region ends with the forward pass
    assert all(p.dtype == torch.float32 for p in trainer.model.parameters())
    with trainer.autocast():
        assert torch.is_autocast_enabled("cpu") == autocast
        loss = forward_loss(toy_batch())
    assert torch.isfinite(loss) and loss.dtype == torch.float32  # the loss itself is FP32


def test_a_model_that_is_not_fp32_is_refused() -> None:
    with pytest.raises(IntegrityError, match="FP32"):
        make_trainer(tiny_model().to(torch.bfloat16))


# --------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------


def batches(count: int, *, seed: int = 0) -> list[dict]:
    return [toy_batch(seed=seed + index) for index in range(count)]


def test_a_loaded_checkpoint_continues_bit_for_bit_including_the_dropout_stream(tmp_path) -> None:
    first = make_trainer(model_config=TINY_DROPOUT, identity={"pairs": "p"})
    for batch in batches(4):
        first.train_step(batch)
    path = tmp_path / "checkpoints" / "step-0000004.pt"
    sidecar = first.save(path, extra={"window": 1})
    assert sidecar["step"] == 4 and sidecar["extra"] == {"window": 1}
    continued = [first.train_step(batch) for batch in batches(3, seed=50)]  # draws dropout masks

    second = make_trainer(tiny_model(TINY_DROPOUT, seed=99), identity={"pairs": "p"})
    assert not same_state(first.model.state_dict(), second.model.state_dict())
    second.load(path)  # the weights, the optimizer, the schedule and the random generators
    assert (second.step, second.cursor, second.physical_steps) == (4, 16, 4)
    resumed = [second.train_step(batch) for batch in batches(3, seed=50)]
    for one, two in zip(continued, resumed, strict=True):
        assert (one.loss, one.gradient_norm, one.learning_rate) == (
            two.loss,
            two.gradient_norm,
            two.learning_rate,
        )
    assert same_state(first.model.state_dict(), second.model.state_dict())
    assert first.optimizer.param_groups[0]["lr"] == second.optimizer.param_groups[0]["lr"]


def test_the_checkpoint_is_the_contract_of_the_generic_checkpoint_functions(tmp_path) -> None:
    trainer = make_trainer(identity={"pairs": "p"}, total_steps=6)
    commit_checkpoint(trainer, tmp_path, window=0)  # step 0
    for batch in batches(2):
        trainer.train_step(batch)
    commit_checkpoint(trainer, tmp_path, window=0)  # step 2 replaces step 0
    for batch in batches(1, seed=7):
        trainer.train_step(batch)
    commit_checkpoint(trainer, tmp_path, window=0)  # step 3 replaces step 2
    names = sorted(path.name for path in (tmp_path / "checkpoints").glob("*.pt"))
    assert names == ["step-0000003.pt"]  # the latest state only
    for batch in batches(3, seed=9):
        trainer.train_step(batch)
    commit_checkpoint(trainer, tmp_path, window=1)  # the milestone
    pointer = read_json(tmp_path / "latest.json")
    assert (pointer["step"], pointer["path"]) == (6, "checkpoints/step-0000006.pt")

    row = {"window": 1, "step": 6, "CIDEr": {"coco": 1.5}}
    best = update_best(tmp_path, None, trainer, row, "coco")
    assert best["path"] == "checkpoints/window-01.weights.pt" and best["CIDEr"] == 1.5
    assert sorted(p.name for p in (tmp_path / "checkpoints").glob("*.pt")) == [
        "step-0000006.pt",
        "window-01.weights.pt",
    ]  # the weights of the best window next to the latest state

    path = tmp_path / pointer["path"]
    sidecar = read_json(path.with_suffix(".pt.json"))
    assert sidecar["sha256"] == pointer["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sidecar["bytes"] == path.stat().st_size
    assert {key: sidecar[key] for key in ("step", "cursor", "total_steps", "seed")} == {
        "step": 6,
        "cursor": 24,
        "total_steps": 6,
        "seed": 1234,
    }
    assert sidecar["identity"] == {"pairs": "p"}
    assert sidecar["extra"] == {"window": 1}
    state = read_checkpoint(path, sidecar["sha256"], what="checkpoint", repair="none")
    for key in ("step", "cursor", "total_steps", "seed", "identity", "extra"):
        assert key in state
    assert state["captioner"] == "viecap" and state["config"] == asdict(trainer.model.config)
    assert state["kind"] == "state"
    assert {"model", "optimizer", "scheduler", "rng"} <= state.keys()
