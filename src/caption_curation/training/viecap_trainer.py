"""ViECap optimizer steps and complete, resumable checkpoints.

The step: forward pass and loss under BF16 autocast (``[training] precision = "bf16"``; "fp32" is
strict FP32, there is no TF32 switch, no ``torch.compile`` and no CUDA graph), backward outside
autocast, one host synchronisation for the loss and the gradient norm (recorded every step, no
clipping, as in the release), AdamW over every parameter of the mapping network and of GPT-2 (FP32
parameters and optimizer state, fused on CUDA) with the settings of the release's
``transformers.AdamW`` (betas .9/.999, epsilon 1e-6, no weight decay) and the learning rate
schedule. The learning rate of optimizer step
``s`` (``s`` steps taken before it) is ``learning_rate * s / warmup_steps`` up to the warm-up, then
falls linearly to 0 at the last step of the budget: step 0 runs at rate 0, the step after the
warm-up at the full rate, the last step at ``learning_rate / (total - warmup)``. A budget not longer
than the warm-up never decays.

A checkpoint (``training.trainer_base``) holds what a bit-exact continuation needs; here the model
record is the network configuration and the parameters, and every random generator is saved
(GPT-2's dropout draws from the global torch generator; the entity masking uses its own keyed
stream and needs nothing saved). The step events have the keys of the
PCM-Net trainer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict

import torch

from ..config.viecap import ViecapConfig
from ..models.viecap import ViecapModel
from ..utils.integrity import require
from .trainer_base import StepEvent, Trainer, to_cpu


class LinearWarmupDecay:
    """The learning-rate factor of optimizer step ``step``: ``step / warmup`` up to the warm-up,
    then linear to 0 at ``total`` (a callable object, so that the scheduler can save and restore
    it)."""

    def __init__(self, warmup_steps: int, total_steps: int) -> None:
        require(
            warmup_steps >= 0 and total_steps > 0,
            "The learning-rate schedule needs a non-negative warm-up and a positive step budget",
            repair="Check the captioner's warmup_steps and the budget",
        )
        self.warmup_steps, self.total_steps = warmup_steps, total_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return step / self.warmup_steps
        return max(0.0, (self.total_steps - step) / max(1, self.total_steps - self.warmup_steps))


class ViecapTrainer(Trainer):
    captioner = "viecap"

    def __init__(
        self,
        model: ViecapModel,
        *,
        viecap: ViecapConfig,
        precision: str,
        total_steps: int,
        seed: int,
        device: str | torch.device,
        identity: Mapping[str, str] | None = None,
    ) -> None:
        require(
            all(parameter.dtype == torch.float32 for parameter in model.parameters()),
            "The ViECap fit trains FP32 master parameters",
            repair="Do not cast the model",
        )
        self.device = torch.device(device)
        require(
            model.device.type == self.device.type,
            f"The model is on {model.device} but the fit runs on {self.device}",
            repair="Move the model to the fit's device before building the trainer",
        )
        super().__init__(
            model,
            seed=seed,
            total_steps=total_steps,
            precision=precision,
            identity=identity,
        )
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=viecap.learning_rate,
            betas=(viecap.adam_beta1, viecap.adam_beta2),
            eps=viecap.adam_epsilon,
            weight_decay=viecap.weight_decay,
            fused=self.device.type == "cuda",
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, LinearWarmupDecay(viecap.warmup_steps, total_steps)
        )

    # ---- optimization ---------------------------------------------------------------------------

    def autocast(self) -> torch.autocast:
        """The region of the forward pass and the loss: BF16 autocast for precision "bf16", none
        for "fp32" (strict FP32)."""
        return torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"
        )

    def train_step(self, batch: Mapping[str, torch.Tensor]) -> StepEvent:
        """One optimizer step on a device batch (``ViecapBatchAssembler.assemble`` moved by
        ``to_device``)."""
        started = self._begin_step()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():  # the forward pass and the loss only; backward runs outside
            loss = self.model.forward_loss(batch)
        loss.backward()
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        require(
            len(parameters) > 0, "The loss reached no parameter", repair="Check the batch and model"
        )
        norm = torch.nn.utils.get_total_norm([p.grad for p in parameters])
        observed_loss, gradient_norm = torch.stack([loss.detach().float(), norm.float()]).tolist()
        if not (math.isfinite(observed_loss) and math.isfinite(gradient_norm)):
            raise FloatingPointError("Non-finite ViECap loss or gradient; optimizer step aborted")
        learning_rate = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        return self._end_step(
            len(batch["caption_ids"]),
            started,
            loss=observed_loss,
            learning_rate=learning_rate,
            gradient_norm=gradient_norm,
        )

    # ---- the checkpoint's own parts -------------------------------------------------------------

    def model_record(self) -> dict:
        return {
            "config": asdict(self.model.config),
            "model": to_cpu(self.model.state_dict()),
        }

    def restore_model(self, state: Mapping) -> None:
        require(
            state["config"] == asdict(self.model.config),
            f"The checkpoint belongs to another ViECap configuration: it was trained with "
            f"{state['config']}, this fit builds {asdict(self.model.config)}",
            repair="Move the fit's directory aside and train it again",
        )
        self.model.load_state_dict(state["model"])
