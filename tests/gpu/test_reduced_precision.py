"""The BF16 training step (``precision`` "bf16").

* The "fp32" step is covered bit for bit by ``test_train_step_regression.py``; here the BF16 step
  (autocast around the forward pass and the loss, backward outside; ``torch.compile`` with CUDA
  graphs, fused Adam) is judged by what it trains: finite losses and gradients, FP32 master
  parameters and gradients, and a mean loss close to the "fp32" step's on the same synthetic
  batches.
* A checkpoint of another precision is refused on resume, and the one of the same precision
  resumes.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu

from test_train_step_regression import (  # noqa: E402
    DATA_SEED,
    MODEL_SEED,
    device_batch,
    synthetic_inputs,
)

STEPS = 120
LEVEL_BAND = 0.1  # of the mean loss over the last 40 steps (loss about 7.5 at this stage)


def make_trainer(precision: str, *, batches: int = STEPS):
    from caption_curation.config import PcmnetConfig
    from caption_curation.models.checkpoint import build_model
    from caption_curation.models.pcmnet import PcmnetModelConfig
    from caption_curation.training.pcmnet_trainer import PcmnetTrainer
    from caption_curation.utils.rng import set_seed

    tags, heads, data = synthetic_inputs(128, batches)
    set_seed(MODEL_SEED)
    model = build_model(
        PcmnetModelConfig(),
        {"clip_ln_weight": heads[0], "clip_ln_bias": heads[1], "clip_projection": heads[2]},
        torch.as_tensor(tags),
        "cuda",
    )
    trainer = PcmnetTrainer(
        model,
        seed=MODEL_SEED,
        total_steps=10**6,
        recipe=PcmnetConfig(),  # the production recipe: warm-up 2,500, betas 0.6 / 0.996, eps 5e-9
        precision=precision,
    )
    set_seed(DATA_SEED)
    return trainer, data


@pytest.fixture(scope="module", autouse=True)
def needs_gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


@pytest.fixture(scope="module")
def fp32_level() -> float:
    trainer, data = make_trainer("fp32")  # the eager reference
    losses = [trainer.train_step(device_batch(batch)).loss for batch in data]
    return float(np.mean(losses[-40:]))


def test_bf16_step_trains_to_the_fp32_level(fp32_level):
    trainer, data = make_trainer("bf16")
    events = [trainer.train_step(device_batch(batch)) for batch in data]
    losses = [event.loss for event in events]
    assert np.isfinite(losses).all()
    assert all(np.isfinite(event.gradient_norm) for event in events)
    assert abs(float(np.mean(losses[-40:])) - fp32_level) <= LEVEL_BAND
    # the band does not say which step ran: it is the production one (fused Adam, compiled forward)
    assert trainer.optimizer.defaults["fused"] is True and trainer._compiled
    for parameter in trainer.model.parameters():
        assert parameter.dtype == torch.float32  # FP32 master weights
        assert parameter.grad is None or parameter.grad.dtype == torch.float32


def test_checkpoint_of_another_precision_is_refused(tmp_path):
    from caption_curation.utils.integrity import IntegrityError

    trainer, data = make_trainer("bf16", batches=2)
    trainer.train_step(device_batch(data[0]))
    trainer.save(tmp_path / "step.pt")
    other, _ = make_trainer("fp32", batches=2)
    with pytest.raises(IntegrityError, match='precision = "bf16"'):
        other.load(tmp_path / "step.pt")
    same, _ = make_trainer("bf16", batches=2)
    same.load(tmp_path / "step.pt")
    assert same.step == 1
