"""Checkpoint files of a fit: the resume state, the weights of the best and of the last window, a
kill between a file and its sidecar or its pointer, one verified read."""

from __future__ import annotations

import hashlib

import pytest
import torch

from caption_curation.training import checkpoints
from caption_curation.training.checkpoints import (
    commit_checkpoint,
    finish_checkpoints,
    has_states,
    read_checkpoint,
    release_states,
    update_best,
)
from caption_curation.utils.integrity import IntegrityError
from caption_curation.utils.io import read_json, write_json


class FakeTrainer:
    """What the checkpoint functions use: a step, ``save`` and ``save_weights`` writing a file and
    then its sidecar (``crash_before_sidecar`` dies between them)."""

    def __init__(self, step, crash_before_sidecar=False):
        self.step = step
        self.crash_before_sidecar = crash_before_sidecar
        self.weights_written = 0

    def _write(self, path, sidecar):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"step {self.step}".encode())
        if self.crash_before_sidecar:
            raise KeyboardInterrupt
        write_json(path.with_suffix(".pt.json"), sidecar)
        return sidecar

    def save(self, path, *, extra=None):
        return self._write(path, {"sha256": f"state-{self.step}", "extra": dict(extra or {})})

    def save_weights(self, path, *, window):
        self.weights_written += 1
        return self._write(path, {"sha256": f"weights-{window}", "window": window})


def names(directory):
    return sorted(path.name for path in (directory / "checkpoints").glob("*.pt"))


def row(window: int, cider: float) -> dict:
    return {"window": window, "step": 10 * window, "CIDEr": {"coco": cider, "flickr30k": 0.0}}


# ---- the resume state ---------------------------------------------------------------------------


def test_only_the_latest_state_stays(tmp_path):
    for step in (10, 20, 30):
        commit_checkpoint(FakeTrainer(step), tmp_path, window=0)
    assert names(tmp_path) == ["step-0000030.pt"]
    assert read_json(tmp_path / "latest.json") == {
        "path": "checkpoints/step-0000030.pt",
        "step": 30,
        "sha256": "state-30",
    }
    assert read_json(tmp_path / "checkpoints/step-0000030.pt.json")["extra"] == {"window": 0}
    assert not (tmp_path / "checkpoints/step-0000020.pt.json").exists()


def test_a_state_killed_between_its_file_and_its_sidecar_is_written_again(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        commit_checkpoint(FakeTrainer(10, crash_before_sidecar=True), tmp_path, window=0)
    assert (tmp_path / "checkpoints/step-0000010.pt").exists()  # the orphan
    commit_checkpoint(FakeTrainer(10), tmp_path, window=0)
    assert (tmp_path / "checkpoints/step-0000010.pt.json").is_file()
    assert read_json(tmp_path / "latest.json")["step"] == 10


def test_a_state_killed_before_the_pointer_moves_it_on_the_next_visit(tmp_path):
    commit_checkpoint(FakeTrainer(10), tmp_path, window=0)
    # a kill after step 20's sidecar, before latest.json moved
    FakeTrainer(20).save(tmp_path / "checkpoints/step-0000020.pt", extra={"window": 0})
    assert read_json(tmp_path / "latest.json")["step"] == 10
    commit_checkpoint(FakeTrainer(20), tmp_path, window=0)
    assert read_json(tmp_path / "latest.json")["step"] == 20
    assert names(tmp_path) == ["step-0000020.pt"]


# ---- the weights of the best window -------------------------------------------------------------


def test_the_first_window_is_the_best_and_its_weights_are_written(tmp_path):
    trainer = FakeTrainer(10)
    best = update_best(tmp_path, None, trainer, row(1, 0.5), "coco")
    assert best == {
        "benchmark": "coco",
        "window": 1,
        "step": 10,
        "CIDEr": 0.5,
        "path": "checkpoints/window-01.weights.pt",
        "sha256": "weights-1",
    }
    assert read_json(tmp_path / "best.json") == best
    assert names(tmp_path) == ["window-01.weights.pt"]


def test_a_better_window_replaces_the_weights_of_the_old_best(tmp_path):
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    best = update_best(tmp_path, best, FakeTrainer(20), row(2, 0.7), "coco")
    assert (best["window"], best["CIDEr"]) == (2, 0.7)
    assert names(tmp_path) == ["window-02.weights.pt"]  # the old best's file and sidecar are gone
    assert not (tmp_path / "checkpoints/window-01.weights.pt.json").exists()
    assert read_json(tmp_path / "best.json")["window"] == 2


def test_a_window_that_does_not_beat_the_best_writes_nothing_and_a_tie_keeps_the_earlier(tmp_path):
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    behind = FakeTrainer(20)
    for window, cider in ((2, 0.4), (3, 0.5)):  # worse, then equal
        assert update_best(tmp_path, best, behind, row(window, cider), "coco") == best
    assert behind.weights_written == 0
    assert names(tmp_path) == ["window-01.weights.pt"]


def test_the_best_window_the_loop_keeps_is_the_window_the_selection_rule_chooses(tmp_path):
    """``update_best`` run window by window and ``evaluation.selection.choose_window`` over all
    windows are one rule: the highest CIDEr of the benchmark, the earliest of equal ones."""
    from caption_curation.evaluation.selection import choose_window

    values = [0.3, 0.6, 0.6, 0.5, 0.9, 0.9, 0.2]
    rows = [row(window, cider) for window, cider in enumerate(values, start=1)]
    best = None
    for each in rows:
        best = update_best(tmp_path, best, FakeTrainer(each["step"]), each, "coco")
    chosen = choose_window(rows, "coco")
    assert (best["window"], best["step"], best["CIDEr"]) == (
        chosen.window,
        chosen.step,
        chosen.CIDEr,
    )
    assert best["window"] == 5  # 0.9 at windows 5 and 6: the earlier one
    assert names(tmp_path) == ["window-05.weights.pt"]


def test_the_best_is_read_on_the_benchmark_named_and_the_others_do_not_matter(tmp_path):
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    louder = {"window": 2, "step": 20, "CIDEr": {"coco": 0.4, "flickr30k": 9.0}}
    assert update_best(tmp_path, best, FakeTrainer(20), louder, "coco") == best


def test_a_window_passed_again_by_a_resumed_fit_needs_no_weights(tmp_path):
    """A fit resumed inside window 3 passes windows 1 and 2 again with the trainer at a later
    step: windows that do not beat the best read back from best.json write nothing."""
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    later = FakeTrainer(25)  # not at the step of the window
    assert update_best(tmp_path, best, later, row(1, 0.5), "coco") == best
    assert update_best(tmp_path, best, later, row(2, 0.3), "coco") == best


def test_weights_are_written_only_at_the_step_of_their_window(tmp_path):
    with pytest.raises(IntegrityError, match="due at step 20, the trainer is at step 25"):
        update_best(tmp_path, None, FakeTrainer(25), row(2, 0.9), "coco")
    assert not (tmp_path / "best.json").exists()


def test_weights_killed_between_their_file_and_their_sidecar_are_written_again(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        update_best(tmp_path, None, FakeTrainer(10, crash_before_sidecar=True), row(1, 0.5), "coco")
    assert names(tmp_path) == ["window-01.weights.pt"]  # the orphan
    assert not (tmp_path / "best.json").exists()
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    assert best["sha256"] == "weights-1" and (tmp_path / "best.json").is_file()


def test_weights_killed_after_their_sidecar_before_the_pointer_are_reused(tmp_path):
    """The window's file is complete but best.json never moved: the next visit points at it
    without writing it again (a file is immutable)."""
    FakeTrainer(10).save_weights(tmp_path / "checkpoints/window-01.weights.pt", window=1)
    again = FakeTrainer(10)
    best = update_best(tmp_path, None, again, row(1, 0.5), "coco")
    assert again.weights_written == 0 and best["sha256"] == "weights-1"
    assert read_json(tmp_path / "best.json") == best


# ---- the last window and the end of a fit -------------------------------------------------------


def test_the_last_window_is_kept_beside_the_best_and_is_the_same_file_when_it_is_the_best(tmp_path):
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.9), "coco")
    final = row(2, 0.4)
    last = finish_checkpoints(tmp_path, FakeTrainer(20), final, "coco")
    assert (last["window"], last["step"], last["CIDEr"]) == (2, 20, 0.4)
    assert read_json(tmp_path / "last.json") == last
    assert names(tmp_path) == ["window-01.weights.pt", "window-02.weights.pt"]
    assert best["path"] != last["path"]

    other = tmp_path / "other"
    best = update_best(other, None, FakeTrainer(10), row(1, 0.5), "coco")
    trainer = FakeTrainer(10)
    last = finish_checkpoints(other, trainer, row(1, 0.5), "coco")
    assert last == best and trainer.weights_written == 0  # the best window is the last
    assert names(other) == ["window-01.weights.pt"]


def test_the_weights_of_the_last_window_are_written_at_its_step(tmp_path):
    with pytest.raises(IntegrityError, match="last window are due at step 20"):
        finish_checkpoints(tmp_path, FakeTrainer(15), row(2, 0.4), "coco")


def test_releasing_the_states_keeps_the_weights(tmp_path):
    update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    finish_checkpoints(tmp_path, FakeTrainer(20), row(2, 0.4), "coco")
    commit_checkpoint(FakeTrainer(20), tmp_path, window=2)
    assert has_states(tmp_path)
    release_states(tmp_path)
    assert names(tmp_path) == ["window-01.weights.pt", "window-02.weights.pt"]
    assert not (tmp_path / "latest.json").exists() and not has_states(tmp_path)
    assert (tmp_path / "checkpoints/window-01.weights.pt.json").is_file()
    release_states(tmp_path)  # nothing left to release


def test_a_state_without_its_pointer_or_its_file_still_counts_as_left_behind(tmp_path):
    update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")
    assert not has_states(tmp_path)
    (tmp_path / "latest.json").write_text("{}")  # the pointer alone
    assert has_states(tmp_path)
    (tmp_path / "latest.json").unlink()
    (tmp_path / "checkpoints/step-0000020.pt.json").write_text("{}")  # a sidecar alone
    assert has_states(tmp_path)


def test_weights_no_pointer_names_are_deleted_with_the_states(tmp_path, monkeypatch):
    """A kill between ``best.json`` and the deletion of the old best leaves the old weights; a
    completed fit holds the weights of its best and last window and nothing else."""
    best = update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")

    def killed(path):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "_remove", killed)
        with pytest.raises(KeyboardInterrupt):
            update_best(tmp_path, best, FakeTrainer(20), row(2, 0.7), "coco")
    assert read_json(tmp_path / "best.json")["window"] == 2
    assert names(tmp_path) == ["window-01.weights.pt", "window-02.weights.pt"]  # the orphan
    finish_checkpoints(tmp_path, FakeTrainer(30), row(3, 0.6), "coco")
    (tmp_path / "checkpoints/window-04.weights.pt").write_bytes(b"x")  # killed before its sidecar
    release_states(tmp_path)
    assert names(tmp_path) == ["window-02.weights.pt", "window-03.weights.pt"]
    assert not (tmp_path / "checkpoints/window-01.weights.pt.json").exists()
    assert not (tmp_path / "checkpoints/window-04.weights.pt").exists()
    assert (tmp_path / "checkpoints/window-02.weights.pt.json").is_file()
    assert (tmp_path / "checkpoints/window-03.weights.pt.json").is_file()


def test_the_states_of_a_fit_without_its_pointers_are_not_released(tmp_path):
    """Without ``best.json`` and ``last.json`` every weights file would look unnamed."""
    update_best(tmp_path, None, FakeTrainer(10), row(1, 0.5), "coco")  # no last.json yet
    with pytest.raises(IntegrityError, match=r"no best\.json and last\.json"):
        release_states(tmp_path)
    assert names(tmp_path) == ["window-01.weights.pt"]


# ---- reading ------------------------------------------------------------------------------------


def test_read_checkpoint_returns_the_payload_and_refuses_a_file_that_differs_from_its_hash(
    tmp_path,
):
    path = tmp_path / "a.pt"
    torch.save({"step": 3, "model": {"w": torch.arange(4.0)}}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    state = read_checkpoint(path, digest, what="differs", repair="restore it")
    assert state["step"] == 3 and torch.equal(state["model"]["w"], torch.arange(4.0))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="differs"):
        read_checkpoint(path, digest, what="differs", repair="restore it")
