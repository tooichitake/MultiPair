"""Training batches of the ViECap captioner: pair rows in, tensors out, with the entity masking.

A pair is a caption row and an image row. The image side is the CLIP global vector of the picture
(``clip_global``, fp16 [N, 512] on disk, scaled to unit length in float32 here; the patch features
are never read). The text side is built from the arrays of ``data.viecap_arrays``: the caption
target and the entities of the caption (its nouns after the release's filter,
``data.viecap_entities``). Every entity of a caption is dropped on its own with the
probability ``[viecap] mask_probability`` (ViECap's entity masking); the entities that stay are
made unique (``person`` may stand for several nouns) and written into the hard prompt
"There are e1, e2 in image." (no entity left: "There are something in image."), the same template
as at inference.

The drops come from a private generator keyed by the training seed and the optimizer step that
consumes the batch (SHA-256-seeded PCG64, like the data order of ``training.budget``): they do not
depend on the model's random state, on the order of the calls, or on whether the fit was resumed,
so a resumed fit sees the masks of an uninterrupted one bit for bit.

Batch (CPU tensors; ``data.prefetch.to_device`` moves them; the names are the ones of
``ViecapModel.forward_loss``)::

    image_global  float32 [B, 512]  unit rows
    prompt_ids    int64   [B, P]    hard prompt, right padded with -1
    prompt_mask   bool    [B, P]    true on the real prompt tokens
    caption_ids   int64   [B, C]    caption target, right padded with -1
    caption_mask  bool    [B, C]    true on the real caption tokens
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from ..config.viecap import ViecapConfig
from ..data.viecap_arrays import PADDING, ViecapArrays
from ..data.viecap_text import PromptPieces, build_prompt_ids
from ..utils.arrays import normalize_rows
from ..utils.integrity import require

MASK_KEY = "viecap-mask/{seed}/{step}"  # the string whose SHA-256 seeds the drops of one step


class RowSource(Protocol):
    """Rows of a feature array by row number (``data.feature_store.RowArray``)."""

    def take(self, rows: np.ndarray) -> np.ndarray: ...


def mask_stream(seed: int, step: int) -> np.random.Generator:
    """The generator of the entity drops of optimizer step ``step`` of the fit with ``seed``."""
    digest = hashlib.sha256(MASK_KEY.format(seed=seed, step=step).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))


class ViecapBatchAssembler:
    """Builds the training batch of one optimizer step from its pair rows.

    ``image_global`` is the CLIP global array over the arm's image index (pool rows, then the arm's
    renders: ``data.feature_store.method_image_arrays``), the rows of ``pairs.image_row``.
    """

    def __init__(
        self,
        arrays: ViecapArrays,
        prompt_pieces: PromptPieces,
        image_global: RowSource,
        viecap: ViecapConfig,
        *,
        seed: int,
    ) -> None:
        require(
            arrays.entity_ids.shape[1] == viecap.max_entities
            and len(prompt_pieces.entities) == len(arrays.entity_table),
            "The ViECap arrays do not have the entity width or table of the configuration (widths)",
            repair="Build the arrays again with the profile's [viecap] settings",
        )
        self.arrays, self.pieces, self.image_global = arrays, prompt_pieces, image_global
        self.mask_probability, self.seed = viecap.mask_probability, seed

    def kept_entities(self, step: int, caption_rows: Sequence[int] | np.ndarray) -> list[list[int]]:
        """The entity table indices that stay in the prompt of each caption of step ``step``, in
        caption order, each once. The drops are drawn for every slot of the entity array, whether
        it holds an entity or not, so that a row's draws do not depend on how many entities its
        neighbours have; an entity listed twice (``person``) has a draw for each entry and is kept
        when either survives."""
        rows = np.asarray(caption_rows, dtype=np.int64)
        entity_ids = np.asarray(self.arrays.entity_ids[rows])  # [B, E] -1 padded
        count = np.asarray(self.arrays.entity_count[rows], dtype=np.int64)  # [B]
        present = np.arange(entity_ids.shape[1])[None] < count[:, None]  # [B, E]
        dropped = mask_stream(self.seed, step).random(entity_ids.shape) < self.mask_probability
        kept = present & ~dropped
        return [
            list(dict.fromkeys(row[mask].tolist()))
            for row, mask in zip(entity_ids, kept, strict=True)
        ]

    def assemble(
        self,
        step: int,
        caption_rows: Sequence[int] | np.ndarray,
        image_rows: Sequence[int] | np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """The batch of optimizer step ``step`` (its zero-based number: the steps taken before
        it) for the pairs (``caption_rows[i]``, ``image_rows[i]``)."""
        captions = np.asarray(caption_rows, dtype=np.int64)
        require(
            captions.ndim == 1 and len(captions) == len(image_rows) > 0,
            "A batch needs as many image rows as caption rows, and at least one",
            repair="Check the pair columns of the step",
        )
        return {
            "image_global": torch.from_numpy(self._images(image_rows)),
            **self._prompts(self.kept_entities(step, captions)),
            **self._captions(captions),
        }

    def _images(self, image_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """float32 [B, 512] unit rows of the pictures (the stored fp16 rows are not unit length)."""
        stored = self.image_global.take(np.asarray(image_rows, dtype=np.int64))  # fp16 [B, 512]
        return normalize_rows(stored, strict=True)

    def _prompts(self, kept: list[list[int]]) -> dict[str, torch.Tensor]:
        prompts = [build_prompt_ids(self.pieces, entities) for entities in kept]
        ids = np.full((len(prompts), max(map(len, prompts))), PADDING, dtype=np.int64)
        for row, prompt in enumerate(prompts):
            ids[row, : len(prompt)] = prompt
        return {
            "prompt_ids": torch.from_numpy(ids),
            "prompt_mask": torch.from_numpy(ids != PADDING),
        }

    def _captions(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        length = np.asarray(self.arrays.caption_length[rows], dtype=np.int64)  # [B]
        width = int(length.max())
        ids = np.asarray(self.arrays.caption_ids[rows], dtype=np.int64)[:, :width]  # [B, C]
        real = np.arange(width)[None] < length[:, None]
        return {
            "caption_ids": torch.from_numpy(np.where(real, ids, PADDING)),
            "caption_mask": torch.from_numpy(real),
        }
