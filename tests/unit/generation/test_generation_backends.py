"""Execution options and snapshot resolution without loading a model (CPU)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from caption_curation.generation import backends
from fakes.generation import (
    FLUX_ID,
    FLUX_REVISION,
    flux_settings,
    plain_execution,
    sd14_initial_settings,
)


def fake_flux_pipe(layers: int = 36) -> SimpleNamespace:
    model = SimpleNamespace(layers=torch.nn.ModuleList(torch.nn.Identity() for _ in range(layers)))
    encoder = SimpleNamespace(
        model=model, config=SimpleNamespace(num_hidden_layers=layers), lm_head=torch.nn.Linear(2, 2)
    )
    return SimpleNamespace(text_encoder=encoder, vae=SimpleNamespace(decoder=object()))


def test_text_encoder_trim_deletes_the_unread_layers_and_the_head() -> None:
    pipe = fake_flux_pipe()
    options = plain_execution(trim_text_encoder=True)
    assert backends.apply_execution_options(pipe, flux_settings(), options) is pipe
    assert len(pipe.text_encoder.model.layers) == 28  # hidden states 9, 18 and 27 are read
    assert pipe.text_encoder.config.num_hidden_layers == 28
    assert isinstance(pipe.text_encoder.lm_head, torch.nn.Identity)
    head = pipe.text_encoder.lm_head
    backends.apply_execution_options(pipe, flux_settings(), options)
    assert pipe.text_encoder.lm_head is head  # applied once


def test_no_options_leave_the_pipeline_untouched() -> None:
    pipe = fake_flux_pipe()
    assert backends.apply_execution_options(pipe, flux_settings(), plain_execution()) is pipe
    backends.apply_execution_options(pipe, sd14_initial_settings(), plain_execution())
    assert len(pipe.text_encoder.model.layers) == 36


def test_pinned_snapshot_requires_a_full_commit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="40-character"):
        backends.pinned_snapshot(FLUX_ID, "main", tmp_path, allow_patterns=["*.json"])


def test_pinned_snapshot_resolves_a_local_commit(tmp_path: Path) -> None:
    snapshot = tmp_path / ("models--" + FLUX_ID.replace("/", "--")) / "snapshots" / FLUX_REVISION
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "model_index.json").write_text("{}")
    (snapshot / "transformer" / "config.json").write_text("{}")
    resolved = backends.pinned_snapshot(
        FLUX_ID, FLUX_REVISION.upper(), tmp_path, allow_patterns=["*.json"]
    )
    assert resolved == snapshot.resolve()
