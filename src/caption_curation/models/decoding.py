"""Beam search of PCM-Net: the best sentence of every image."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812  (the PyTorch convention)
from torch import Tensor

from .pcmnet import LayerMemory

BOS_EOS = 0  # the vocabulary's index 0 starts and ends a sentence

if TYPE_CHECKING:
    from .pcmnet import PCMNet


def _reorder(states: Tensor, beam: Tensor, batch: int, beams: int) -> Tensor:
    """states [batch * beams, ...] -> [batch * K, ...]: the beams ``beam`` [batch, K] per image."""
    shape = states.shape[1:]
    index = beam.view(batch, -1, *([1] * len(shape))).expand(batch, -1, *shape)
    return torch.gather(states.view(batch, beams, *shape), 1, index).view(-1, *shape)


@torch.inference_mode()
def beam_search(
    model: PCMNet, patches: Tensor, global_features: Tensor, *, beam_size: int, max_length: int
) -> tuple[Tensor, Tensor]:
    """The best sentence of every image: token ids [B, L] and their log-probabilities [B, L].

    The model must be in eval mode. It changes the model's tag buffer (see ``_unit_length_``), so a
    caller that continues training restores it (``training.pcmnet_decode.decode_pcmnet`` does).
    """
    batch = len(patches)
    device = patches.device
    encoded, visual_mask = model.encode_visual(patches, global_features)
    layers = model.decoder.g_layers
    # The visual tokens stay the same for a whole sentence, so their keys and values are projected
    # once per layer; those of the earlier steps are kept and reordered with the beams.
    visual = [LayerMemory(*layer.x_att.self.memory(encoded, encoded)) for layer in layers]
    first = visual[0].keys
    no_steps = first.new_empty((batch, first.shape[1], 0, first.shape[3]))
    past = [LayerMemory(no_steps, no_steps) for _ in layers]
    tokens = torch.full((batch,), BOS_EOS, dtype=torch.long, device=device)
    sentence_score = torch.zeros((batch, 1, 1), device=device)
    alive = torch.ones((batch, beam_size, 1), device=device)
    words: list[Tensor] = []
    word_scores: list[Tensor] = []
    for step in range(max_length):
        beams = 1 if step == 0 else beam_size
        hidden = model.token_embed.step(tokens, step)
        for index, layer in enumerate(layers):
            hidden, past[index] = layer.step(hidden, past[index], visual[index], visual_mask)
        word_score = F.log_softmax(model.predictor(hidden), dim=-1).view(batch, beams, -1)
        vocabulary = word_score.shape[-1]
        candidates = sentence_score + word_score
        if step > 0:
            alive = alive * (tokens.view(batch, beams) != BOS_EOS).float().unsqueeze(-1)
            word_score = word_score * alive.expand_as(word_score)
            # A finished sentence continues only with token 0, at its own score.
            finished = sentence_score.expand_as(candidates).contiguous()
            finished[:, :, 1:] = -999
            candidates = alive * candidates + finished * (1 - alive)
        ranked, order = torch.topk(candidates.view(batch, -1), beam_size, dim=-1)
        beam = torch.div(order, vocabulary, rounding_mode="floor")  # [B, beam_size]
        chosen = order - beam * vocabulary
        by_beam = beam.unsqueeze(-1)
        past = [
            LayerMemory(*(_reorder(part, beam, batch, beams) for part in memory)) for memory in past
        ]
        sentence_score = ranked.unsqueeze(-1)
        alive = torch.gather(alive, 1, by_beam)
        words = [torch.gather(word, 1, by_beam) for word in words]
        words.append(chosen.unsqueeze(-1))
        taken = torch.gather(word_score, 1, by_beam.expand(batch, beam_size, vocabulary))
        word_scores = [torch.gather(score, 1, by_beam) for score in word_scores]
        word_scores.append(torch.gather(taken, 2, chosen.unsqueeze(-1)))
        tokens = chosen.view(-1)
        if step == 0:
            visual = [
                LayerMemory(*(part.repeat_interleave(beam_size, dim=0) for part in memory))
                for memory in visual
            ]
            if visual_mask is not None:
                visual_mask = visual_mask.repeat_interleave(beam_size, dim=0)
    _, best = torch.sort(sentence_score, 1, descending=True)
    first = best.expand(batch, beam_size, max_length)
    token_ids = torch.gather(torch.cat(words, -1), 1, first)[:, 0]
    log_probabilities = torch.gather(torch.cat(word_scores, -1), 1, first)[:, 0]
    return token_ids, log_probabilities
