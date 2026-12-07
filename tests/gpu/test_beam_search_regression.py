"""``beam_search`` against values recorded from the upstream PCM-Net decoder on the same weights and
inputs, across several batches (the model's tag buffer changes between them). The tokens are equal;
the keys and values are kept between steps since 2026-11-05, which moves the last bits of the
log-probabilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from caption_curation.models.checkpoint import build_model
from caption_curation.models.decoding import beam_search
from caption_curation.models.pcmnet import PcmnetModelConfig
from caption_curation.utils.rng import set_seed

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "beam_search_golden.json"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.regression,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


def test_beam_search_writes_the_tokens_of_the_recorded_upstream_decoder():
    golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rng = np.random.default_rng(golden["input_seed"])
    tags = rng.standard_normal((400, 512)).astype(np.float32)
    tags /= np.linalg.norm(tags, axis=1, keepdims=True)
    heads = {
        "clip_ln_weight": 1 + 0.1 * rng.standard_normal(768).astype(np.float32),
        "clip_ln_bias": 0.1 * rng.standard_normal(768).astype(np.float32),
        "clip_projection": (rng.standard_normal((768, 512)) / np.sqrt(768)).astype(np.float32),
    }
    batches = [
        (
            rng.standard_normal((8, 49, 768)).astype(np.float32),
            rng.standard_normal((8, 512)).astype(np.float32),
        )
        for _ in golden["batches"]
    ]
    set_seed(golden["model_seed"])
    model = build_model(PcmnetModelConfig(), heads, torch.as_tensor(tags), "cuda").eval()
    for (patches, global_features), expected in zip(batches, golden["batches"], strict=True):
        tokens, word_scores = beam_search(
            model,
            torch.as_tensor(patches).cuda(),
            torch.as_tensor(global_features).cuda(),
            beam_size=golden["beam_size"],
            max_length=golden["max_length"],
        )
        assert tokens.cpu().tolist() == expected["token_ids"]
        assert word_scores.sum(-1).cpu().tolist() == pytest.approx(
            expected["log_probability"], abs=1e-3
        )
