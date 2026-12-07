"""The batched, cached beam and greedy searches against the ViECap release's ``beam_search`` and
``greedy_search`` (copied verbatim into ``fakes.viecap_release``): the same token sequence for
random prefixes of different lengths, in one batch and alone, and the quirks the release has."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from caption_curation.models.viecap_decoding import (
    SearchResult,
    beam_search,
    pack_prefix,
)
from fakes import viecap_release
from fakes.vectors import unit_rows
from fakes.viecap_model import TINY, tiny_model

END_TEXTS = (".", " .")
# A small vocabulary, in which the two stop tokens are a sixth of it: hypotheses stop often.
SMALL = dataclasses.replace(TINY, vocab_size=16)
STOP_TOKENS = (3, 9)


class StubTokenizer:
    """What the release's search asks of the tokenizer: the ids of the two end-of-sentence texts
    and a decode that keeps the ids (the test compares tokens, not text)."""

    def __init__(self, stop_ids: tuple[int, int]) -> None:
        self.ids = dict(zip(END_TEXTS, stop_ids, strict=True))

    def encode(self, text: str) -> list[int]:
        return [self.ids[text]]

    def decode(self, ids) -> list[int]:
        return [int(token) for token in ids]


def prefixes(model, count: int, *, seed: int):
    """``count`` random prefixes: the soft prompts [count, L, D] and hard prompts of 1 to 9 ids."""
    vocabulary = model.config.vocab_size
    rng = np.random.default_rng(seed)
    soft = model.soft_prompt(torch.as_tensor(unit_rows(count, seed=seed))).detach()
    prompts = [
        rng.integers(0, vocabulary - 1, size=int(rng.integers(1, 10))).tolist()
        for _ in range(count)
    ]
    return soft, prompts


def release_tokens(model, soft, prompt, *, beam_size, max_new_tokens, stop_ids) -> list[int]:
    """The best hypothesis of the release's search for one prefix."""
    wte = model.language_model.transformer.wte
    embeddings = torch.cat([soft, wte(torch.tensor(prompt))])[None].detach()
    with torch.no_grad():
        texts = viecap_release.beam_search(
            embeddings=embeddings,
            beam_width=beam_size,
            max_len=max_new_tokens,
            tokenizer=StubTokenizer(stop_ids),
            model=model.language_model,
        )
    return texts[0]


def our_tokens(model, soft, prompts, *, beam_size, max_new_tokens, stop_ids) -> SearchResult:
    wte = model.language_model.transformer.wte
    prefix, valid = pack_prefix(soft, prompts, wte)
    return beam_search(
        model.language_model,
        prefix,
        valid,
        beam_size=beam_size,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
    )


def written(result: SearchResult, row: int) -> list[int]:
    return result.token_ids[row, : int(result.lengths[row])].tolist()


@pytest.mark.parametrize(("beam_size", "seed"), [(5, 0), (5, 1), (3, 2)])
def test_the_search_returns_the_release_hypothesis_in_a_batch_and_alone(beam_size, seed) -> None:
    model = tiny_model(SMALL, seed=seed)
    soft, prompts = prefixes(model, 60, seed=10 + seed)
    settings = {"beam_size": beam_size, "max_new_tokens": 14, "stop_ids": STOP_TOKENS}
    expected = [
        release_tokens(model, soft[row], prompt, **settings) for row, prompt in enumerate(prompts)
    ]
    together = our_tokens(model, soft, prompts, **settings)
    assert [written(together, row) for row in range(60)] == expected
    for row, prompt in enumerate(prompts):  # a row decodes the same alone as in the batch
        alone = our_tokens(model, soft[row : row + 1], [prompt], **settings)
        assert written(alone, 0) == expected[row]
    stopped = [tokens[-1] in STOP_TOKENS for tokens in expected]
    assert together.stopped.tolist() == stopped
    # the sample covers what the rules are about: hypotheses that stopped early, hypotheses that
    # ran out of tokens, and images of one batch that end at different steps
    assert 10 <= sum(stopped) <= 55
    assert len({len(tokens) for tokens in expected}) >= 5
    assert any(len(tokens) < 14 for tokens in expected)


def test_the_search_with_gpt2_stop_ids_and_a_larger_vocabulary_equals_the_release() -> None:
    config = dataclasses.replace(TINY, vocab_size=800)
    model = tiny_model(config, seed=3)
    soft, prompts = prefixes(model, 12, seed=4)
    stop_ids = (13, 764)  # "." and " ." in GPT-2
    settings = {"beam_size": 5, "max_new_tokens": 10, "stop_ids": stop_ids}
    together = our_tokens(model, soft, prompts, **settings)
    for row, prompt in enumerate(prompts):
        assert written(together, row) == release_tokens(model, soft[row], prompt, **settings)


def test_the_score_is_the_summed_log_probability_of_the_returned_tokens() -> None:
    model = tiny_model(SMALL, seed=5)
    soft, prompts = prefixes(model, 8, seed=6)
    settings = {"beam_size": 5, "max_new_tokens": 12, "stop_ids": STOP_TOKENS}
    result = our_tokens(model, soft, prompts, **settings)
    wte = model.language_model.transformer.wte
    for row, prompt in enumerate(prompts):
        tokens = written(result, row)
        base = torch.cat([soft[row], wte(torch.tensor(prompt))]).detach()
        total = 0.0
        for position, token in enumerate(tokens):
            inputs = torch.cat([base, wte(torch.tensor(tokens[:position], dtype=torch.long))])
            with torch.no_grad():
                logits = model.language_model(inputs_embeds=inputs[None]).logits[0, -1]
            total += logits.log_softmax(-1)[token].item()
        assert result.scores[row].item() == pytest.approx(total, abs=1e-3)


def test_the_first_token_is_chosen_by_raw_log_probability() -> None:
    model = tiny_model(SMALL, seed=2)
    soft, prompts = prefixes(model, 6, seed=3)
    wte = model.language_model.transformer.wte
    prefix, valid = pack_prefix(soft, prompts, wte)
    one = beam_search(
        model.language_model,
        prefix,
        valid,
        beam_size=1,
        max_new_tokens=1,
        stop_token_ids=STOP_TOKENS,
    )
    for row, prompt in enumerate(prompts):
        base = torch.cat([soft[row], wte(torch.tensor(prompt))]).detach()
        with torch.no_grad():
            logits = model.language_model(inputs_embeds=base[None]).logits[0, -1]
        assert one.token_ids[row, 0].item() == logits.argmax().item()
        assert one.lengths[row].item() == 1


def test_a_stop_token_first_stops_the_hypothesis_at_length_one() -> None:
    """A tiny vocabulary of which both stop tokens are the likely first tokens: some images stop
    at the first token and keep their one-token hypothesis while the others go on."""
    config = dataclasses.replace(TINY, vocab_size=6)
    model = tiny_model(config, seed=1)
    soft, prompts = prefixes(model, 40, seed=7)
    result = our_tokens(model, soft, prompts, beam_size=2, max_new_tokens=9, stop_ids=(0, 1))
    first_stops = [
        row for row in range(40) if int(result.lengths[row]) == 1 and result.stopped[row].item()
    ]
    longer = [row for row in range(40) if int(result.lengths[row]) > 1]
    assert first_stops and longer
    for row in first_stops:
        assert written(result, row)[0] in (0, 1)


def release_greedy_tokens(model, soft, prompt, *, max_new_tokens, stop_ids) -> list[int]:
    """The hypothesis of the release's greedy search for one prefix."""
    wte = model.language_model.transformer.wte
    embeddings = torch.cat([soft, wte(torch.tensor(prompt))])[None].detach()
    with torch.no_grad():
        return viecap_release.greedy_search(
            embeddings=embeddings,
            max_len=max_new_tokens,
            tokenizer=StubTokenizer(stop_ids),
            model=model.language_model,
        )


@pytest.mark.parametrize(
    ("vocabulary", "stop_ids", "seed"), [(16, STOP_TOKENS, 0), (800, (13, 764), 1)]
)
def test_a_beam_of_one_returns_the_release_greedy_hypothesis_in_a_batch_and_alone(
    vocabulary, stop_ids, seed
) -> None:
    config = dataclasses.replace(SMALL, vocab_size=vocabulary)
    model = tiny_model(config, seed=seed)
    soft, prompts = prefixes(model, 50, seed=20 + seed)
    settings = {"max_new_tokens": 14, "stop_ids": stop_ids}
    expected = [
        release_greedy_tokens(model, soft[row], prompt, **settings)
        for row, prompt in enumerate(prompts)
    ]
    wte = model.language_model.transformer.wte

    def ours(rows: slice, chosen: list[list[int]]) -> SearchResult:
        prefix, valid = pack_prefix(soft[rows], chosen, wte)
        return beam_search(
            model.language_model,
            prefix,
            valid,
            beam_size=1,
            max_new_tokens=14,
            stop_token_ids=stop_ids,
        )

    together = ours(slice(0, 50), prompts)
    assert [written(together, row) for row in range(50)] == expected
    for row, prompt in enumerate(prompts):
        assert written(ours(slice(row, row + 1), [prompt]), 0) == expected[row]
    if vocabulary == 16:  # stops and runs out of tokens both happen
        assert any(tokens[-1] in stop_ids for tokens in expected)
        assert any(len(tokens) == 14 for tokens in expected)
        assert len({len(tokens) for tokens in expected}) >= 4
