"""The trainer contract that both captioners share, on a toy trainer: the step bookkeeping, the
complete checkpoint (round trip, corruption, refusals, identity warnings) and the keys the captioner
adds to it."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import nn

from caption_curation.training.trainer_base import StepEvent, Trainer, to_cpu
from caption_curation.utils.integrity import IntegrityError, WarningLog, require
from caption_curation.utils.io import read_json


class ToyTrainer(Trainer):
    """A linear model; a step draws one random number (so that a restored random state shows)."""

    captioner = "toy"

    def __init__(
        self,
        *,
        width: int = 3,
        seed: int = 7,
        total_steps: int = 6,
        precision: str = "fp32",
        identity: Mapping[str, str] | None = None,
        fail_at: int | None = None,
    ) -> None:
        torch.manual_seed(0)
        super().__init__(
            nn.Linear(width, 1),
            seed=seed,
            total_steps=total_steps,
            precision=precision,
            identity=identity,
        )
        self.width, self.fail_at = width, fail_at
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: 1 / (1 + s))
        self.notes: list[int] = []

    def train_step(self, batch: Mapping[str, torch.Tensor]) -> StepEvent:
        started = self._begin_step()
        self.optimizer.zero_grad()
        noise = float(torch.rand(()))
        loss = ((self.model(batch["x"]) - batch["y"]) ** 2).mean() + 1e-3 * noise
        loss.backward()
        observed = float(loss.detach())
        if self.step == self.fail_at:
            raise FloatingPointError("a step that fails midway")
        rate = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.notes.append(self.step + 1)
        return self._end_step(
            len(batch["x"]), started, loss=observed, learning_rate=rate, gradient_norm=0.0
        )

    def model_record(self) -> dict:
        return {"config": {"width": self.width}, "model": to_cpu(self.model.state_dict())}

    def restore_model(self, state: Mapping) -> None:
        require(
            state["config"] == {"width": self.width},
            "The checkpoint belongs to another toy configuration",
            repair="Use a checkpoint of this fit",
        )
        self.model.load_state_dict(state["model"])

    def extra_state(self) -> dict:
        return {"notes": list(self.notes)}

    def restore_extra(self, state: Mapping) -> None:
        self.notes = list(state["notes"])


def batch(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 3, generator=generator)
    return {"x": x, "y": torch.randn(4, 1, generator=generator)}


def losses(trainer: ToyTrainer, seeds: range) -> list[float]:
    return [trainer.train_step(batch(seed)).loss for seed in seeds]


def test_a_step_is_counted_and_reported_as_an_event() -> None:
    trainer = ToyTrainer(total_steps=2)
    event = trainer.train_step(batch(1))
    assert isinstance(event, StepEvent) and (event.step, event.cursor) == (1, 4)
    assert set(event.record()) == {
        "step",
        "cursor",
        "loss",
        "learning_rate",
        "gradient_norm",
        "step_seconds",
    }
    assert (trainer.step, trainer.cursor, trainer.physical_steps) == (1, 4, 1)
    assert trainer.physical_seconds == event.step_seconds
    trainer.train_step(batch(2))
    with pytest.raises(RuntimeError, match="complete"):
        trainer.train_step(batch(3))


def test_a_checkpoint_continues_bit_for_bit_with_the_captioners_extra_state(tmp_path: Path) -> None:
    first = ToyTrainer(identity={"pairs": "p"})
    losses(first, range(1, 3))
    sidecar = first.save(tmp_path / "step.pt", extra={"window": 1})
    assert sidecar["step"] == 2 and sidecar["extra"] == {"window": 1}
    continued = losses(first, range(3, 6))

    state = torch.load(tmp_path / "step.pt", map_location="cpu", weights_only=False)
    assert state["captioner"] == "toy" and state["notes"] == [1, 2]  # extra_state at the top level
    assert {"model", "config", "optimizer", "scheduler", "rng", "identity", "extra"} <= set(state)

    second = ToyTrainer(identity={"pairs": "p"})
    assert second.load(tmp_path / "step.pt")["sha256"] == sidecar["sha256"]
    assert (second.step, second.cursor, second.physical_steps) == (2, 8, 2)
    assert second.notes == [1, 2]
    assert losses(second, range(3, 6)) == continued  # weights, momentum, schedule and rng
    assert second.notes == first.notes == [1, 2, 3, 4, 5]
    weights = zip(first.model.parameters(), second.model.parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in weights)


def test_a_corrupt_file_is_refused(tmp_path: Path) -> None:
    ToyTrainer().save(tmp_path / "step.pt")
    data = bytearray((tmp_path / "step.pt").read_bytes())
    data[len(data) // 2] ^= 0xFF
    (tmp_path / "broken.pt").write_bytes(bytes(data))
    (tmp_path / "broken.pt.json").write_bytes((tmp_path / "step.pt.json").read_bytes())
    with pytest.raises(IntegrityError, match="corrupt"):
        ToyTrainer().load(tmp_path / "broken.pt")


def test_a_sidecar_that_names_another_hash_is_refused(tmp_path: Path) -> None:
    ToyTrainer().save(tmp_path / "step.pt")
    sidecar = read_json(tmp_path / "step.pt.json")
    (tmp_path / "step.pt.json").write_text(json.dumps({**sidecar, "sha256": "0" * 64}))
    with pytest.raises(IntegrityError, match="corrupt"):
        ToyTrainer().load(tmp_path / "step.pt")


def test_a_partial_step_is_not_saved_and_the_trainer_stays_unusable(tmp_path: Path) -> None:
    trainer = ToyTrainer(fail_at=1)
    trainer.train_step(batch(1))
    with pytest.raises(FloatingPointError):
        trainer.train_step(batch(2))
    assert trainer.step == 1
    with pytest.raises(IntegrityError, match="partial"):
        trainer.save(tmp_path / "step.pt")
    with pytest.raises(RuntimeError, match="failed midway"):
        trainer.train_step(batch(3))


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"seed": 8}, "another seed or a longer budget"),
        ({"total_steps": 1}, "another seed or a longer budget"),  # the file is at step 2
        ({"precision": "bf16"}, "trained with precision 'fp32', this fit uses 'bf16'"),
        ({"width": 4}, "another toy configuration"),
    ],
    ids=["seed", "budget", "precision", "configuration"],
)
def test_a_checkpoint_of_another_fit_is_refused(tmp_path: Path, other: dict, message: str) -> None:
    trainer = ToyTrainer()
    losses(trainer, range(1, 3))
    trainer.save(tmp_path / "step.pt")
    with pytest.raises(IntegrityError, match=message):
        ToyTrainer(**other).load(tmp_path / "step.pt")


def test_a_checkpoint_of_another_captioner_is_refused(tmp_path: Path) -> None:
    ToyTrainer().save(tmp_path / "step.pt")

    class OtherTrainer(ToyTrainer):
        captioner = "other"

    with pytest.raises(IntegrityError, match="belongs to the captioner 'toy'"):
        OtherTrainer().load(tmp_path / "step.pt")


def test_a_checkpoint_of_an_earlier_schema_is_refused_with_its_version(tmp_path: Path) -> None:
    ToyTrainer().save(tmp_path / "step.pt")
    state = torch.load(tmp_path / "step.pt", map_location="cpu", weights_only=False)
    older = tmp_path / "older.pt"
    torch.save({k: v for k, v in state.items() if k != "kind"} | {"schema": 4}, older)
    sidecar = read_json(tmp_path / "step.pt.json")
    older.with_suffix(".pt.json").write_text(
        json.dumps({**sidecar, "sha256": hashlib.sha256(older.read_bytes()).hexdigest()})
    )
    with pytest.raises(IntegrityError, match="checkpoint schema 4, this code reads schema 5"):
        ToyTrainer().load(older)


def test_the_weights_file_holds_the_model_alone_and_is_not_a_resumable_state(
    tmp_path: Path,
) -> None:
    trainer = ToyTrainer()
    losses(trainer, range(1, 4))
    sidecar = trainer.save_weights(tmp_path / "window-02.weights.pt", window=2)
    assert (sidecar["window"], sidecar["step"], sidecar["seed"]) == (2, 3, 7)
    assert (
        sidecar["sha256"]
        == hashlib.sha256((tmp_path / "window-02.weights.pt").read_bytes()).hexdigest()
    )
    state = torch.load(tmp_path / "window-02.weights.pt", map_location="cpu", weights_only=False)
    assert state["kind"] == "weights" and state["captioner"] == "toy" and state["window"] == 2
    assert state["config"] == {"width": 3} and state["seed"] == 7 and state["precision"] == "fp32"
    assert not {"optimizer", "scheduler", "rng", "cursor", "notes"} & state.keys()
    other = nn.Linear(3, 1)
    other.load_state_dict(state["model"])  # rebuilds the model without the training state
    assert all(
        torch.equal(a, b)
        for a, b in zip(trainer.model.parameters(), other.parameters(), strict=True)
    )
    with pytest.raises(IntegrityError, match="weights file, not a resumable training state"):
        ToyTrainer().load(tmp_path / "window-02.weights.pt")


def test_the_weights_of_a_partial_step_are_not_saved(tmp_path: Path) -> None:
    trainer = ToyTrainer(fail_at=0)
    with pytest.raises(FloatingPointError):
        trainer.train_step(batch(1))
    with pytest.raises(IntegrityError, match="partial"):
        trainer.save_weights(tmp_path / "w.pt", window=1)


def test_a_differing_input_identity_only_warns(tmp_path: Path) -> None:
    ToyTrainer(identity={"pairs": "p1", "recipe": "r"}).save(tmp_path / "step.pt")
    WarningLog.bind(tmp_path / "warnings.jsonl")
    try:
        loaded = ToyTrainer(identity={"pairs": "p2", "recipe": "r"})
        loaded.load(tmp_path / "step.pt")
    finally:
        WarningLog.bind(None)
    rows = [json.loads(line) for line in (tmp_path / "warnings.jsonl").read_text().splitlines()]
    assert [(row["kind"], row["key"]) for row in rows] == [("training_input", "pairs")]
    assert loaded.identity == {"pairs": "p2", "recipe": "r"}  # the current fit keeps its own
