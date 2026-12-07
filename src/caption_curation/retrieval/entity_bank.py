"""The zero-shot entity retrieval of ViECap: a CLIP text bank of the vocabulary and the top-k rule.

At inference the entities of the hard prompt are not known; they are retrieved from the image
embedding (paper section 4.2 and appendix A). Every class name is written into the prompt
templates, encoded by CLIP's text tower and averaged (the prompt ensemble); the probability of a
class is the softmax over the whole vocabulary of cosine / temperature; the top-k classes whose
probability reaches the threshold are the entities, most probable first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from ..utils.arrays import normalize_rows
from ..utils.integrity import require

TextEncoder = Callable[[Sequence[str]], np.ndarray]  # texts -> projected CLIP vectors [N, 512]


def build_entity_bank(
    text_encoder: TextEncoder,
    names: Sequence[str],
    templates: Sequence[str],
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    """The text bank [V, 512] float32 of unit rows, row ``i`` for ``names[i]``.

    Every name is written into every template (``template.format(name)``), each text is encoded and
    scaled to unit length, the templates of a name are averaged and the mean is scaled to unit
    length again. At most ``batch_size`` texts go to the encoder at a time.
    """
    require(len(names) > 0, "The entity bank needs names", repair="Pass the vocabulary")
    require(len(templates) > 0, "The entity bank needs a template", repair="Pass the templates")
    names_per_batch = max(1, batch_size // len(templates))
    parts = []
    for start in range(0, len(names), names_per_batch):
        chunk = names[start : start + names_per_batch]
        texts = [template.format(name) for name in chunk for template in templates]
        embeddings = normalize_rows(text_encoder(texts), strict=True)  # [c * T, 512]
        mean = embeddings.reshape(len(chunk), len(templates), -1).mean(axis=1)  # [c, 512]
        parts.append(normalize_rows(mean, strict=True))
    return np.concatenate(parts)


def retrieval_probabilities(
    image_global: Tensor | np.ndarray,
    bank: Tensor | np.ndarray,
    *,
    temperature: float,
) -> Tensor:
    """The softmax over the vocabulary of cosine / temperature, float32 [B, V].

    The image rows are scaled to unit length here (a row that already is one is unchanged); the
    bank rows are unit rows already.
    """
    images = torch.as_tensor(image_global).float()  # [B, 512]
    classes = torch.as_tensor(bank, device=images.device).float()  # [V, 512]
    images = images / images.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.softmax(images @ classes.T / temperature, dim=-1)


def retrieve_entities(
    image_global: Tensor | np.ndarray,
    bank: Tensor | np.ndarray,
    *,
    top_k: int,
    temperature: float,
    threshold: float,
) -> list[list[int]]:
    """The retrieved entities of every image: vocabulary indices by descending probability.

    The ``top_k`` most probable classes of the full-vocabulary softmax are taken first and those
    whose probability is below ``threshold`` are dropped (a class at exactly the threshold is kept,
    as the release's ``top_k_categories`` does), so an image has 0 to ``top_k`` entities.
    """
    with torch.no_grad():
        probabilities = retrieval_probabilities(image_global, bank, temperature=temperature)
        best, index = probabilities.topk(min(top_k, probabilities.shape[-1]), dim=-1)  # [B, k]
        keep = (best >= threshold).cpu().tolist()
        index = index.cpu().tolist()
    return [
        [entity for entity, kept in zip(row, mask, strict=True) if kept]
        for row, mask in zip(index, keep, strict=True)
    ]
