"""Decoding of the ViECap captioner: the packed prefix and the beam search.

The language model is a GPT-2 that reads a prefix (the soft prompt and the hard entity prompt of
an image) and then writes the caption. Rows of one batch have prefixes of different lengths (the
retrieval returns 0 to ``top_k`` entities and an entity may take several BPE tokens), so the
prefixes are packed with LEFT padding: every row ends with its last prompt token and the first
caption token is predicted at the last column. Pad columns are masked as keys and are given their
own position as the only key, so no attention row is empty (an empty row is a NaN in some
attention kernels). The positions of the real tokens are 0, 1, 2, ... in every row, as in
training, so a row decodes the same alone and in a batch.

The beam search is the one of the ViECap release (``search.py::beam_search``) in a batched,
cached form. ``beam_size`` hypotheses per image; the first token is chosen by raw log-probability;
from the second step on the expansions of every hypothesis compete by the average log-probability
(the summed log-probability divided by the length the hypothesis would have), a hypothesis that
has written a stop token (the ids of "." and " .") continues with token 0 at no cost and its
length no longer grows, and the search of an image ends when all its hypotheses have stopped or
after ``max_new_tokens`` tokens. The best hypothesis is the one of the highest final average
log-probability; its tokens run to its length, the stop token included. The greedy search of the
release (``search.py::greedy_search``) writes the most probable token at every step and ends at
the first stop token; it is this search with ``beam_size = 1``, whose ranking has nothing left to
decide.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import DynamicCache, GPT2LMHeadModel


def pack_prefix(
    soft_prompt: Tensor, prompts: Sequence[Sequence[int]], embed: Callable[[Tensor], Tensor]
) -> tuple[Tensor, Tensor]:
    """The input of the first decoding pass: soft prompt, then hard prompt, LEFT padded.

    soft_prompt [B, L, D]; ``prompts`` the token ids of every image's hard prompt (lengths differ);
    ``embed`` maps token ids [B, P] to embeddings [B, P, D]. Returns the embeddings [B, W, D] with
    W = L + the longest prompt (pad columns are zero) and the validity mask [B, W] of the real
    columns.
    """
    batch, prefix, width = soft_prompt.shape
    lengths = torch.tensor([len(prompt) for prompt in prompts], device=soft_prompt.device)
    longest = int(lengths.max()) if batch else 0
    ids = torch.zeros(batch, longest, dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, : len(prompt)] = torch.tensor(prompt, dtype=torch.long)
    prompt_embeddings = embed(ids.to(soft_prompt.device))
    source = torch.cat([soft_prompt.to(prompt_embeddings.dtype), prompt_embeddings], dim=1)
    pad = longest - lengths  # [B] columns of padding in front of the row
    columns = torch.arange(prefix + longest, device=soft_prompt.device)[None]  # [1, W]
    index = (columns - pad[:, None]).clamp(min=0)  # [B, W] the source column of a column
    valid = columns >= pad[:, None]
    packed = source.gather(1, index[..., None].expand(-1, -1, width)) * valid[..., None]
    return packed, valid


def attention_mask(valid: Tensor, *, queries: int, dtype: torch.dtype) -> Tensor:
    """The additive attention mask [N, 1, queries, S] of the last ``queries`` positions.

    valid [N, S] marks the real key columns. A query sees the real keys up to itself (causal) and
    always itself, so a pad query is never left with no key.
    """
    keys = valid.shape[1]
    columns = torch.arange(keys, device=valid.device)[None, :]  # [1, S]
    rows = torch.arange(keys - queries, keys, device=valid.device)[:, None]  # [Q, 1]
    allowed = ((columns <= rows) & valid[:, None, :]) | (columns == rows)  # [N, Q, S]
    mask = torch.zeros(allowed.shape, dtype=dtype, device=valid.device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)


FILL_TOKEN = 0  # a stopped hypothesis continues with this token at no cost (as in the release)


@dataclass(frozen=True)
class SearchResult:
    """The best hypothesis of every image.

    ``token_ids`` [B, T] long: its tokens, valid up to ``lengths``; ``lengths`` [B] long: the
    number of its tokens, the stop token included; ``stopped`` [B] bool: whether it ended on a
    stop token (it did not when the search ran out of tokens); ``scores`` [B] float32: the sum of
    the log-probabilities of its tokens.
    """

    token_ids: Tensor
    lengths: Tensor
    stopped: Tensor
    scores: Tensor


@torch.inference_mode()
def beam_search(
    language_model: GPT2LMHeadModel,
    prefix: Tensor,
    valid: Tensor,
    *,
    beam_size: int,
    max_new_tokens: int,
    stop_token_ids: Sequence[int],
) -> SearchResult:
    """Beam search from a left-padded prefix (``pack_prefix``): prefix [B, W, D], valid [B, W].

    The prefix is run once, its keys and values are kept in a cache and copied to the ``beam_size``
    beams of the image; every step feeds one token per beam and reorders the cache by the parent
    beam of the chosen hypotheses. Every image follows the rules of the module docstring on its
    own: the state of an image whose hypotheses have all stopped is not touched by the steps the
    other images still need.
    """
    batch = prefix.shape[0]
    transformer, head = language_model.transformer, language_model.lm_head
    device = prefix.device
    stops = torch.as_tensor(list(stop_token_ids), device=device)
    real = valid.long().sum(dim=1)  # [B] real prefix columns, also the position of the next token
    cache = DynamicCache(config=language_model.config)
    hidden = transformer(
        inputs_embeds=prefix,
        attention_mask=attention_mask(valid, queries=valid.shape[1], dtype=prefix.dtype),
        position_ids=(valid.long().cumsum(dim=1) - 1).clamp(min=0),
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state[:, -1]
    first = head(hidden).float().log_softmax(dim=-1)  # [B, vocabulary]
    vocabulary = first.shape[-1]
    scores, tokens = first.topk(beam_size, dim=-1)  # [B, K] summed log-probability, last token
    cache.batch_repeat_interleave(beam_size)  # rows b * K + k
    valid = valid.repeat_interleave(beam_size, dim=0)  # [B * K, S] grows by one column per step
    lengths = torch.ones(batch, beam_size, device=device)  # [B, K] tokens of every hypothesis
    stopped = torch.isin(tokens, stops)  # [B, K]
    history = tokens.unsqueeze(-1)  # [B, K, steps] the tokens of every hypothesis
    only_fill = torch.full((vocabulary,), float("-inf"), device=device)
    only_fill[FILL_TOKEN] = 0.0
    beams = torch.arange(beam_size, device=device)[None]  # [1, K]
    for step in range(1, max_new_tokens):
        ended = stopped.all(dim=1)  # [B] images that are done
        if bool(ended.all()):
            break
        valid = torch.cat([valid, valid.new_ones(valid.shape[0], 1)], dim=1)
        hidden = transformer(
            input_ids=tokens.reshape(-1, 1),
            attention_mask=attention_mask(valid, queries=1, dtype=prefix.dtype),
            position_ids=(real + step - 1).repeat_interleave(beam_size)[:, None],
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state[:, -1]
        log_probability = head(hidden).float().log_softmax(dim=-1).view(batch, beam_size, -1)
        log_probability = torch.where(stopped.unsqueeze(-1), only_fill, log_probability)
        total = scores.unsqueeze(-1) + log_probability  # [B, K, vocabulary]
        grown = lengths + (~stopped)  # a hypothesis that has not stopped gains this token
        average, order = (total / grown.unsqueeze(-1)).view(batch, -1).topk(beam_size, dim=-1)
        parent = torch.div(order, vocabulary, rounding_mode="floor")  # [B, K]
        tokens = order - parent * vocabulary
        parent = torch.where(ended[:, None], beams, parent)  # a finished image keeps its beams
        tokens = torch.where(ended[:, None], FILL_TOKEN, tokens)
        lengths = grown.gather(1, parent)
        scores = torch.where(ended[:, None], scores, average * lengths)
        stopped = stopped.gather(1, parent) | torch.isin(tokens, stops)
        rows = torch.arange(batch, device=device)[:, None] * beam_size + parent
        cache.reorder_cache(rows.reshape(-1))
        history = history.gather(1, parent.unsqueeze(-1).expand(-1, -1, history.shape[-1]))
        history = torch.cat([history, tokens.unsqueeze(-1)], dim=-1)
    best = (scores / lengths).argmax(dim=1)  # [B] the highest average log-probability
    image = torch.arange(batch, device=device)
    return SearchResult(
        history[image, best],
        lengths[image, best].long(),
        stopped[image, best],
        scores[image, best],
    )
