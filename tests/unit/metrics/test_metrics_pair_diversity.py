"""The diversity block on a tiny pair set whose numbers can be counted by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caption_curation.metrics.concepts import TermMatrix
from caption_curation.metrics.pair_diversity import diversity
from fakes.pairs import make_pairs

TEXTS = ["a red dog", "a blue cat", "a red car", "a green cat", "a purple bird"]


def test_counts_shares_and_reuse_of_a_known_pair_set():
    # captions 0-3 keep pairs, caption 4 is dropped; picture 5 is a render (pool of 5 pictures)
    given = make_pairs(
        [0, 0, 1, 2, 2, 3], [0, 5, 1, 1, 2, 3], [0, 1, 0, 0, 0, 0], [1, 2, 1, 1, 2, 1]
    )
    block = diversity(given, num_captions=5, num_images=6, words=TermMatrix.from_words(TEXTS))
    assert block.pairs == 6 and block.captions == 5 and block.captions_with_pairs == 4
    assert block.pictures_per_caption == {"1": 2, "2": 2}
    assert block.mean_pictures_per_caption == 1.5
    assert (block.unique_pictures, block.unique_sd_pictures, block.unique_render_pictures) == (
        5,
        4,
        1,
    )
    assert block.render_pair_share == pytest.approx(1 / 6)
    assert block.own_pair_share == pytest.approx(4 / 6)
    assert block.reuse["max_reuse"] == 2 and block.reuse["unique_images"] == 5
    assert block.reuse_histogram == {"0": 1, "1": 4, "2": 1}  # picture 4 is unused
    shares = np.array([1, 2, 1, 1, 1]) / 6  # pairs per used picture 0, 1, 2, 3, 5
    entropy = -float((shares * np.log(shares)).sum())
    assert block.reuse["effective_images"] == pytest.approx(math.exp(entropy))
    # eight word types; the dropped caption 4 owned "purple" and "bird"
    assert (block.words["types_total"], block.words["types_kept"]) == (8, 6)
    assert block.words["js_to_source"] > 0
    assert block.concepts is None and block.concept_js_by_kind is None


def test_keeping_every_caption_does_not_move_the_distribution():
    given = make_pairs(range(5), range(5), [0] * 5)
    block = diversity(given, num_captions=5, num_images=5, words=TermMatrix.from_words(TEXTS))
    assert block.words["js_to_source"] == pytest.approx(0.0, abs=1e-12)
    assert block.own_pair_share is None  # no role column
    assert block.render_pair_share == 0.0 and block.unique_render_pictures == 0
    assert block.reuse["max_reuse"] == 1 and block.reuse["effective_images"] == pytest.approx(5)


def test_the_record_is_plain_json():
    import json

    given = make_pairs([0, 1], [0, 1], [0, 0])
    block = diversity(given, num_captions=5, num_images=5, words=TermMatrix.from_words(TEXTS))
    assert json.loads(json.dumps(block.to_record()))["pairs"] == 2


def test_a_set_without_pairs_has_no_diversity_block():
    with pytest.raises(ValueError, match="without pairs"):
        diversity(
            make_pairs([], [], []), num_captions=5, num_images=5, words=TermMatrix.from_words([])
        )
