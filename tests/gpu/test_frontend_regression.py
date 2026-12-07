"""The SynC front end reproduces the stored COCO retrieval and round-trip arrays (GPU, minutes).

From the features of the kept reference front end ``r18-coco-frontend`` (computed by the r9 to r17
code, the arrays of its ``prefix`` directory), the exhaustive bidirectional Top-50 and the MiniLM
round-trip scores are recomputed with the current code and compared with those arrays: indices
exactly, similarities and scores bit for bit.

    python -m pytest tests/gpu/test_frontend_regression.py -m "gpu and regression" -s
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import load_config
from caption_curation.data.feature_store import FeatureStore
from caption_curation.retrieval.sync import bidirectional_top50, roundtrip_scores

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/interim/features/r18-coco-frontend"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.regression,
    pytest.mark.skipif(
        not (ARCHIVE / "prefix").is_dir(), reason="needs the kept COCO reference front end"
    ),
]


def test_retrieval_and_roundtrip_scores_match_the_stored_reference(tmp_path: Path) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    settings = load_config(ROOT / "configs/coco.toml").sync
    store = FeatureStore.open(ARCHIVE / "features")
    prefix = ARCHIVE / "prefix"
    retrieval = bidirectional_top50(
        store["siglip_text"], store["siglip_image"], tmp_path / "retrieval", settings, device="cuda"
    )
    for name, ours in (
        ("forward_top50_indices", retrieval.forward_indices),
        ("reverse_top50_indices", retrieval.reverse_indices),
        ("forward_top50_similarities", retrieval.forward_scores),
        ("reverse_top50_similarities", retrieval.reverse_scores),
    ):
        theirs = np.load(prefix / f"{name}.npy", mmap_mode="r")
        assert ours.shape == theirs.shape, name
        differing = int((np.asarray(ours) != np.asarray(theirs)).any(axis=1).sum())
        print(f"{name}: {differing} rows differ")
        assert differing == 0, name
    k, r = settings.forward_k, settings.reverse_k
    scores = roundtrip_scores(
        store["sbert_text"],
        retrieval.forward_indices[:, :k],
        retrieval.reverse_indices[:, :r],
        tmp_path,
        settings,
        device="cuda",
    )
    np.testing.assert_array_equal(
        np.asarray(scores), np.load(prefix / "edge_scores.npy", mmap_mode="r")
    )
