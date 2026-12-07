"""PCM-Net optimizer steps and complete, resumable checkpoints.

The training step (regression-tested against a recorded 300-step reference): one multi-tensor
finiteness check of all gradients and a single host synchronization for the loss and the gradient
flag, gradient-value clipping, Adam and the Noam schedule. ``precision`` selects the arithmetic of
the step and, with it, the execution path; there is no other switch.

"bf16" (the recipe of every fit of the study, CUDA only) follows the
PyTorch AMP recipe (docs.pytorch.org/docs/2.15/notes/amp_examples.html): ``torch.autocast`` wraps
the forward pass and the loss only, the backward pass runs outside it, the parameters, the
gradients and the Adam state stay FP32 (fused Adam), and BF16 needs no gradient scaler. The model
forward is compiled once with ``torch.compile`` in "reduce-overhead" mode (Inductor captures the
CUDA graphs of the forward and backward pass itself). The concept selection of the visual embedding
runs in FP32 under autocast (see ``models.pcmnet``); the step enables TF32 matmuls for it, as in
every fit of the study. "fp32" is the eager reference on any device: strict FP32, plain Adam, no
compilation, no graph.

A checkpoint (``training.trainer_base``) holds, beside the common state, this model's parameters
and its mutable nonpersistent buffers, and the last 128 step events (``history``).
"""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from typing import Any

import torch

from ..config import PcmnetConfig
from ..models.checkpoint import nonpersistent_buffers, restore_model_state
from ..models.pcmnet import PCMNET_COMMIT, PCMNet, PcmnetModelConfig
from ..utils.env import toolchain_environment
from ..utils.integrity import require
from .trainer_base import StepEvent, Trainer, to_cpu

# The constants of the upstream recipe; the configured ones are in ``config.PcmnetConfig``. The
# learning rate comes from the Noam schedule, BASE_LR only stands in the optimizer's state.
BASE_LR = 0.0005
GRADIENT_CLIP_VALUE = 0.1
NOAM_FACTOR = 1.0


def limit_compile_workers() -> None:
    """One Inductor compile thread per process instead of a worker pool.

    Every process that compiles keeps a pool of worker subprocesses of about 0.8 GiB each; three
    concurrent fits held 2.7 GiB more than they need (measured 2026-11-08: peak anonymous memory
    of the 3-fit stage 8.2 GiB with one compile thread against more than 10.9 GiB with the pool, in
    a 12 GiB cgroup). The compiled code is the same, only a cold compile takes longer, once: the
    compile cache persists.
    """
    import torch._inductor.config as inductor_config

    inductor_config.compile_threads = 1


class NoamLR(torch.optim.lr_scheduler.LRScheduler):
    """factor * size^-0.5 * min(step^-0.5, step * warmup^-1.5)."""

    def __init__(
        self, optimizer: torch.optim.Optimizer, model_size: int, factor: float, warmup: int
    ) -> None:
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        step = self.last_epoch + 1
        rate = self.model_size ** (-0.5) * min(step ** (-0.5), step * self.warmup ** (-1.5))
        return [self.factor * rate for _ in self.base_lrs]


@contextmanager
def tf32_matmul() -> Iterator[None]:
    """TF32 matmul/cuDNN only inside the BF16 training step; decoding and scoring stay strict
    FP32."""
    previous = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous[:2]
        torch.set_float32_matmul_precision(previous[2])


class PcmnetTrainer(Trainer):
    captioner = "pcmnet"

    def __init__(
        self,
        model: PCMNet,
        *,
        seed: int,
        total_steps: int,
        recipe: PcmnetConfig,
        precision: str,
        identity: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(  # checks that the precision is a known one
            model, seed=seed, total_steps=total_steps, precision=precision, identity=identity
        )
        require(
            all(parameter.dtype == torch.float32 for parameter in model.parameters()),
            "PCM-Net trains FP32 master parameters",
            repair="Do not cast the model",
        )
        require(
            precision == "fp32" or model.device.type == "cuda",
            "BF16 autocast, CUDA graphs and fused Adam need CUDA",
            repair='Use precision "fp32" on the CPU',
        )
        self._compiled = False
        options = {"fused": True} if precision == "bf16" else {}  # the default is not fused=False
        self.optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=BASE_LR,
            betas=(recipe.adam_beta1, recipe.adam_beta2),
            eps=recipe.adam_epsilon,
            weight_decay=0.0,
            **options,
        )
        self.scheduler = NoamLR(
            self.optimizer,
            model_size=model.config.hidden_size,
            factor=NOAM_FACTOR,
            warmup=recipe.warmup_steps,
        )
        self.history: deque = deque(maxlen=128)  # the last step events

    # ---- optimization ---------------------------------------------------------------------------

    def train_step(self, batch: Mapping[str, Any]) -> StepEvent:
        started = self._begin_step()
        self.model.train()
        with tf32_matmul() if self.precision == "bf16" else nullcontext():
            self._compile_forward()
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():  # the forward pass and the loss only; backward runs outside
                loss = self.model.forward_loss(batch)
            loss.backward()
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            found_inf = torch.zeros((), dtype=torch.float32, device=loss.device)
            norm = torch.zeros((), dtype=torch.float32, device=loss.device)
            if gradients:
                # Inverse scale 1.0: the gradients are unchanged bit for bit.
                torch._amp_foreach_non_finite_check_and_unscale_(
                    gradients, found_inf, torch.ones((), dtype=torch.float32, device=loss.device)
                )
                # Recorded only (before clipping); it rides on the same single host synchronization.
                norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
            observed_loss, gradient_flag, gradient_norm = torch.stack(
                [loss.detach().float(), found_inf, norm.float()]
            ).tolist()
            if not math.isfinite(observed_loss):
                raise FloatingPointError("Non-finite PCM-Net loss; optimizer step aborted")
            if not gradients or gradient_flag != 0.0:
                raise FloatingPointError("Non-finite gradient; optimizer step aborted")
            torch.nn.utils.clip_grad_value_(self.model.parameters(), GRADIENT_CLIP_VALUE)
            learning_rate = self.optimizer.param_groups[0]["lr"]
            self.optimizer.step()
            self.scheduler.step()
        event = self._end_step(
            len(batch["input_ids"]),
            started,
            loss=observed_loss,
            learning_rate=learning_rate,
            gradient_norm=gradient_norm,
        )
        self.history.append(event.record())
        return event

    def _autocast(self):
        """The autocast region of the forward pass (none for "fp32")."""
        if self.precision == "fp32":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _compile_forward(self) -> None:
        """Compile the model's forward once (precision "bf16") in "reduce-overhead" mode, with
        Inductor's CUDA graphs. The submodules stay eager, which decoding uses."""
        if self._compiled or self.precision == "fp32":
            return
        os.environ.update(toolchain_environment())
        limit_compile_workers()
        # The backward pass runs outside autocast: the compiled backward must not re-enter the
        # forward's autocast region (the PyTorch AMP note on torch.compile).
        torch._functorch.config.backward_pass_autocast = "off"
        self.model.forward = torch.compile(self.model.forward, mode="reduce-overhead")
        self._compiled = True

    # ---- the checkpoint's own parts -------------------------------------------------------------

    def model_record(self) -> dict:
        return {
            "upstream_commit": PCMNET_COMMIT,
            "config": asdict(self.model.config),
            "model": to_cpu(self.model.state_dict()),
            "nonpersistent_buffers": to_cpu(nonpersistent_buffers(self.model)),
        }

    def restore_model(self, state: Mapping) -> None:
        require(
            PcmnetModelConfig.from_checkpoint(state["config"]) == self.model.config,
            "The checkpoint belongs to another PCM-Net configuration",
            repair="Use a checkpoint of this fit",
        )
        restore_model_state(
            self.model,
            {
                "upstream_commit": state["upstream_commit"],
                "config": state["config"],
                "model": state["model"],
                "nonpersistent_buffers": state["nonpersistent_buffers"],
            },
        )

    def extra_state(self) -> dict:
        return {"history": list(self.history)}

    def restore_extra(self, state: Mapping) -> None:
        self.history = deque(state["history"], maxlen=128)
