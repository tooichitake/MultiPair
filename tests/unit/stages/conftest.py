"""The stage-06 fixture of the evaluation stage tests: decoding and metrics are fakes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.context import RunContext
from caption_curation.evaluation import scoring as evaluation_scoring
from caption_curation.evaluation.splits import EvalSplit
from caption_curation.metrics.result import MetricResult
from caption_curation.stages import evaluation as evaluation_stage
from caption_curation.stages import evaluation_scoring as scoring_stage
from fakes.evaluation import Calls
from fakes.fits import DOMAIN_IMAGES, fake_corpus_scores
from fakes.stage_inputs import (
    CAPTIONS,
    PRIORITY_KNOBS,
    best_with_poor_match_captions,
    context,
    finish,
    stage_02_best,
)


@pytest.fixture
def staged(monkeypatch):
    """Stage 06 without metrics, models or evaluation data: the scorer reads the CIDEr of an image
    from its fake caption (``fakes.fits.caption``), the splits and the extended metrics are fakes
    that count their calls, and the image count of the review needs no prepared pool."""
    calls = Calls()

    class Resources:
        def release(self):
            pass

    class FakeSplits(dict):
        def __missing__(self, domain):
            ids = DOMAIN_IMAGES[domain]
            split = self[domain] = EvalSplit(domain, ids, {i: ["a dog"] for i in ids}, None, None)
            return split

    def score_captions(predictions, references, *, metrics, corpus):
        calls.score += 1
        assert list(predictions) == list(references)
        return fake_corpus_scores(predictions, metrics)

    def extended_metrics(predictions, split, resources, per_image_cider):
        calls.extended += 1
        values = np.arange(len(predictions), dtype=float)
        return {
            "clip": MetricResult({"clipscore": values}, {"clipscore": float(values.mean())}),
            "diversity": MetricResult({}, {"distinct_1": 0.1, "vocabulary_used": 900}),
            "rarity_cider": MetricResult({}, {"mean_by_bin": [1.2, 1.1, 1.0, 0.9, 0.8]}),
        }

    monkeypatch.setattr(evaluation_stage, "image_count", lambda ctx, method: 100_000)
    monkeypatch.setattr(evaluation_stage, "eval_resources", lambda ctx: Resources())
    monkeypatch.setattr(evaluation_stage, "EvalSplits", lambda ctx: FakeSplits())
    monkeypatch.setattr(scoring_stage, "extended_metrics", extended_metrics)
    monkeypatch.setattr(evaluation_scoring, "score_captions", score_captions)
    return calls


@pytest.fixture
def ranked(tmp_path: Path) -> RunContext:
    """A context whose stage 03 is finished: a pilot of 10 rows and the ranking of 200 captions
    (the identity order reversed, so the best-ranked caption is the last one)."""
    ctx = context(tmp_path, "repair")
    directory = finish(ctx, "selection")
    (directory / "pilot").mkdir()
    (directory / "ranking").mkdir()
    np.save(directory / "pilot" / "rows.npy", np.arange(0, 100, 10))
    np.save(directory / "ranking" / "order.npy", np.arange(CAPTIONS)[::-1].copy())
    return ctx


@pytest.fixture
def priority(ranked: RunContext) -> RunContext:
    """The ``ranked`` source (pilot 0, 10, ..., 90; learned order 199, 198, ...) with stage 02
    (rows 190-194 and 100-114 the poorest served) and the caption texts, read by the arm
    ``repair`` with a poorly matched pool of 20 captions and a poorly matched group of 6."""
    stage_02_best(ranked, best_with_poor_match_captions())
    return context(ranked.root, "repair", **PRIORITY_KNOBS)
