"""The PCM-Net training step reproduces the golden values recorded from the frozen implementation.

``fixtures/train_step_golden.json`` holds what the step produced on 300 synthetic batches (fixed
seeds, FP32 master weights). Until 2026-11-02 the oracle was the r17 trainer, compared in the same
run; its equality with this step was confirmed once and the golden values were recorded from the
confirmed step (the fixture's ``provenance`` says when, where and with which code). The r17 code
was then deleted.

* The "fp32" step (eager, strict FP32, plain Adam; the only path the CPU tests run): the per-step
  losses, the learning rates and the hash of the final model, optimizer, scheduler and RNG state
  must be identical bit for bit.
* The recipe of the study, the "bf16" step (autocast, ``torch.compile`` with CUDA graphs, fused
  Adam), is judged by what it trains in ``tests/gpu/test_reduced_precision.py``: it is not
  run-to-run deterministic (the accuracy must not drop; bit equality is not asked).

Bit equality of the "fp32" step holds for the recorded environment (torch, CUDA, GPU:
``provenance``). After a deliberate change of the step, or of the environment, re-record on a
confirmed state:

    PYTHONPATH=src python tests/gpu/test_train_step_regression.py --record
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "train_step_golden.json"
STEPS = 300
INPUT_SEED = 20261024
MODEL_SEED, DATA_SEED = 1234, 3301
# Sources that define the step (hashed into the provenance: the working tree can be dirty).
STEP_SOURCES = ("models", "training")

RECIPE = {"batch": 32, "precision": "fp32"}  # the upstream optimizer defaults, eager


def synthetic_inputs(batch: int, steps: int, vocab: int = 10200):
    rng = np.random.default_rng(INPUT_SEED)
    tags = rng.standard_normal((400, 512)).astype(np.float32)
    tags /= np.linalg.norm(tags, axis=1, keepdims=True)
    heads = (
        1 + 0.1 * rng.standard_normal(768).astype(np.float32),
        0.1 * rng.standard_normal(768).astype(np.float32),
        (rng.standard_normal((768, 512)) / np.sqrt(768)).astype(np.float32),
    )
    batches = []
    for _ in range(steps):
        length = rng.integers(5, 20, size=batch)
        inputs = np.zeros((batch, 20), dtype=np.int64)
        targets = np.full((batch, 20), -1, dtype=np.int64)
        for row, size in enumerate(length):
            words = rng.integers(1, vocab, size=size)
            inputs[row, 1 : size + 1] = words[:19]
            targets[row, :size] = words
            targets[row, size] = 0
        batches.append(
            {
                "image_patches": rng.standard_normal((batch, 49, 768)).astype(np.float32),
                "image_global": rng.standard_normal((batch, 512)).astype(np.float32),
                "input_ids": inputs,
                "target_ids": targets,
                "loss_weights": rng.uniform(1.5, 4.0, size=batch),
            }
        )
    return tags, heads, batches


def device_batch(batch):
    return {
        "image_patches": torch.as_tensor(batch["image_patches"], device="cuda"),
        "image_global": torch.as_tensor(batch["image_global"], device="cuda"),
        "input_ids": torch.as_tensor(batch["input_ids"], device="cuda"),
        "target_ids": torch.as_tensor(batch["target_ids"], device="cuda"),
        "loss_weights": torch.as_tensor(batch["loss_weights"], dtype=torch.float32, device="cuda"),
    }


def state_hash(model, optimizer, scheduler) -> str:
    digest = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str((array.dtype, array.shape)).encode())
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(repr(key).encode())
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode())

    visit(model.state_dict())
    visit(dict(model.named_buffers()))
    visit({name: parameter.grad for name, parameter in model.named_parameters()})
    visit(optimizer.state_dict())
    visit(scheduler.state_dict())
    visit(torch.get_rng_state())
    visit(torch.cuda.get_rng_state())
    return digest.hexdigest()


def run_step():
    """Train 300 steps of the recipe on the synthetic batches: (losses, learning rates, hash)."""
    from caption_curation.config import PcmnetConfig
    from caption_curation.models.checkpoint import build_model
    from caption_curation.models.pcmnet import PcmnetModelConfig
    from caption_curation.training.pcmnet_trainer import PcmnetTrainer
    from caption_curation.utils.rng import set_seed

    tags, heads, batches = synthetic_inputs(RECIPE["batch"], STEPS)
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
        recipe=PcmnetConfig(
            warmup_steps=10000, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8
        ),
        precision=RECIPE["precision"],
    )
    set_seed(DATA_SEED)
    events = [trainer.train_step(device_batch(batch)) for batch in batches]
    losses = [event.loss for event in events]
    rates = [event.learning_rate for event in events]
    return losses, rates, state_hash(model, trainer.optimizer, trainer.scheduler)


def load_golden() -> dict:
    if not FIXTURE.is_file():
        pytest.skip(f"no golden values at {FIXTURE.relative_to(ROOT)}")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def environment() -> dict:
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


@pytest.fixture(scope="module")
def golden() -> dict:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    return load_golden()


def test_golden_matches_the_recipe_here(golden):
    assert golden["recipe"] == RECIPE, "the recipe differs from the fixture's"
    assert golden["steps"] == STEPS


def test_the_fp32_step_is_bitwise_equal_to_golden(golden):
    expected = golden["fp32_batch32"]
    losses, rates, final_hash = run_step()
    context = f"recorded in {golden['provenance']['environment']}, run in {environment()}"
    assert rates == expected["learning_rates"], context
    assert losses == expected["losses"], context
    assert final_hash == expected["state_hash"], context


# ---- recording --------------------------------------------------------------------------------


def step_sources() -> dict[str, str]:
    base = ROOT / "src/caption_curation"
    files = []
    for entry in STEP_SOURCES:
        path = base / entry
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
        if "__pycache__" not in path.parts
    }


def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def dump(value, indent: int = 0) -> str:
    """JSON with one line per key and every list of numbers on one line (exact float reprs)."""
    pad = " " * (indent + 1)
    if isinstance(value, dict) and value:
        items = [f"{pad}{json.dumps(key)}: {dump(item, indent + 1)}" for key, item in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    return json.dumps(value)


def record(path: Path) -> dict:
    """Run the current step and write the golden values (a deliberate act, see the docstring)."""
    losses, rates, final_hash = run_step()
    losses_again, rates_again, hash_again = run_step()
    if (losses, rates, final_hash) != (losses_again, rates_again, hash_again):
        raise RuntimeError("the fp32 step is not reproducible; do not record golden")
    golden = {
        "provenance": {
            "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_head": git("rev-parse", "HEAD"),
            "git_src_dirty": bool(git("status", "--porcelain", "--", "src")),
            "step_sources_sha256": step_sources(),
            "environment": environment(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "input_seed": INPUT_SEED,
            "model_seed": MODEL_SEED,
            "data_seed": DATA_SEED,
        },
        "steps": STEPS,
        "recipe": RECIPE,
        "fp32_batch32": {
            "losses": losses,
            "learning_rates": rates,
            "state_hash": final_hash,
            "reproduced_in_the_same_process": True,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(golden) + "\n", encoding="utf-8")
    return golden


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=FIXTURE)
    record(parser.parse_args().out)
