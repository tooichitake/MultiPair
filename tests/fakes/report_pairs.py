"""The pair files and vectors of the synthetic study of the report tests: the pairs of every arm
of every source (the report reads their round-trip scores), and the stores of the pool's SigLIP2
image vectors and sentence vectors and of the image vectors of the renders of every arm that renders
(the report reads them for the similarity of the images and of the captions of one caption)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caption_curation.data.feature_store import FeatureStore
from caption_curation.recipes import PairingRecipe
from caption_curation.stages import layout
from fakes import report_paths as paths
from fakes.report_pictures import pairs_of, render_set
from fakes.report_records import CAPTIONS, savez, seed_of

VECTOR_WIDTH = 8  # the width of a synthetic SigLIP2 vector (the real one is 768)
TEXT_WIDTH = 6  # the width of a synthetic sentence vector (the real one is 384)


def write_original_pairs(run: Path, arm: str) -> None:
    """The source's own pairs: one picture per caption, a round-trip score only for some (the
    others are NaN, as in the records of the real source's own pairs)."""
    caption = np.arange(CAPTIONS, dtype=np.int32)
    score = np.where(caption % 3 == 0, np.nan, 0.5 + (caption % 5) / 10).astype(np.float32)
    savez(
        layout.method_dir(paths.stage(run, "features_assignment"), arm) / "pairs.npz",
        caption_row=caption,
        image_row=caption.astype(np.int64),
        rank=np.full(CAPTIONS, -1, dtype=np.int16),
        score=score,
        origin=np.zeros(CAPTIONS, dtype=np.int8),
    )


def write_arm_pairs(run: Path, arm: str, recipe: PairingRecipe) -> None:
    """The pairs and the render set of an arm that pairs, without the picture files (a source with
    pictures has them from ``report_pictures.write_arm_pictures``)."""
    rendered = render_set(arm, recipe.selection.share if recipe.renders else None)
    directory = paths.arm_directory(run, "pairing", arm)
    savez(directory / "pairs.npz", **pairs_of(arm, recipe, rendered))
    savez(
        directory / layout.RENDER_ROWS,
        caption_row=rendered,
        image_row=CAPTIONS + np.arange(len(rendered), dtype=np.int64),
        image_id=np.array([f"image:render{row}" for row in rendered], dtype="<U32"),
        sha256=np.array([""] * len(rendered), dtype="<U64"),
    )


def write_vectors(run: Path, arm: str, recipe: PairingRecipe) -> None:
    """The SigLIP2 image vectors of the pool (once) and of the renders of an arm that renders: a
    pool vector per caption row, a vector per render in the order of the arm's render set."""
    rendered = render_set(arm, recipe.selection.share if recipe.renders else None)
    pool = paths.stage(run, "features_assignment") / layout.FEATURES
    if not (pool / "index.json").is_file():
        _store(
            pool,
            siglip_image=seed_of("siglip", "pool").normal(size=(CAPTIONS, VECTOR_WIDTH)),
            sbert_text=seed_of("sbert", "pool").normal(size=(CAPTIONS, TEXT_WIDTH)),
        )
    if len(rendered):
        generated = paths.arm_directory(run, "pairing", arm) / layout.FEATURES
        vectors = seed_of("siglip", arm).normal(size=(len(rendered), VECTOR_WIDTH))
        _store(generated, view=True, siglip_image=vectors)


def _store(directory: Path, *, view: bool = False, **arrays: np.ndarray) -> None:
    """Write ``arrays`` as a store; a ``view`` keeps them in the reverse order and reads them back
    through a ``row_map``, as the arm's store reads the render bank."""
    directory.mkdir(parents=True, exist_ok=True)
    store = FeatureStore(directory)
    for name, vectors in arrays.items():
        file = directory / f"{name}.npy"
        np.save(file, (vectors[::-1] if view else vectors).astype(np.float32))
        store.add(name, file)
        if view:
            store.set_row_map(name, np.arange(len(vectors))[::-1])
    store.save()
