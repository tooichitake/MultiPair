"""The render-free feature columns of a caption, one function per group: SD-picture candidates,
own pictures, the SD flow, hubness, neighbourhood and text."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ..config import SelectionConfig
from ..utils.memory import iter_blocks

SD_CANDIDATES = (
    "sd_best_rt",
    "sd_second_rt",
    "sd_mean_rt15",
    "sd_min_rt15",
    "sd_n_ge_theta",
    "sd_n_ge_090",
    "sd_n_eq1",
    "sd_best_lt_theta",
    "sd_sim_top1",
    "sd_sim_15",
    "sd_sim_mean15",
    "sd_sim_gap",
    "sd_sim_mean50",
)


OWN_PICTURES = (
    "own_sd_rank50",
    "own_sd_in_top15",
    "own_sd_rt",
    "fit_sd",
    "fit_sd_minus_top1",
    "fit_sd_minus_mean50",
)


SD_FLOW = (
    "flow_chosen_rank",
    "flow_chosen_rt",
    "flow_loss",
    "flow_crowd",
    "flow_chosen_own",
    "flow_own_pic_uses",
)


HUBNESS = (
    "n2_caption_hub",
    "sdpic_indeg15",
    "sdpic_need15",
    "sdpic_poor15",
    "sdpic_indeg50",
    "sdpic_poor50",
)


NEIGHBOURHOOD = ("nb_best_rt_mean", "nb_best_rt_min", "nb_poor_share")


TEXT = (
    "n_chars",
    "n_words",
    "n_unique",
    "mean_wlen",
    "n_comma",
    "min_logfreq",
    "mean_logfreq",
    "n_rare",
    "n_very_rare",
    "dup_count",
)


def sd_candidate_columns(
    edge_scores: np.ndarray, top50_similarities: np.ndarray, *, theta: float
) -> dict[str, np.ndarray]:
    """The round trip of the SD Top-15 (``[n, 15]``) and the similarities of the Top-50
    (``[n, 50]``, descending) of a block of captions."""
    best = edge_scores.max(1)
    descending = np.sort(edge_scores, axis=1)[:, ::-1]
    top15 = np.asarray(top50_similarities[:, : edge_scores.shape[1]])
    return {
        "sd_best_rt": best,
        "sd_second_rt": descending[:, 1],
        "sd_mean_rt15": edge_scores.mean(1),
        "sd_min_rt15": descending[:, -1],
        "sd_n_ge_theta": (edge_scores >= theta).sum(1),
        "sd_n_ge_090": (edge_scores >= 0.9).sum(1),
        "sd_n_eq1": (edge_scores >= 0.9999).sum(1),
        "sd_best_lt_theta": best < theta,
        "sd_sim_top1": top15[:, 0],
        "sd_sim_15": top15[:, -1],
        "sd_sim_mean15": top15.mean(1),
        "sd_sim_gap": top15[:, 0] - top15[:, -1],
        "sd_sim_mean50": np.asarray(top50_similarities).mean(1),
    }


def own_picture_columns(
    rows: np.ndarray,
    edge_scores: np.ndarray,
    forward_indices: np.ndarray,
    top50_indices: np.ndarray,
    top50_similarities: np.ndarray,
    fit_sd: np.ndarray,
) -> dict[str, np.ndarray]:
    """The caption's own SD picture (picture row = caption row) in a block of captions.

    ``rows`` are the caption rows of the block; ``fit_sd`` is the SigLIP2 cosine between each
    caption and its own picture. A picture outside the Top-50 has rank 50, outside the Top-15 a
    round trip of 0.
    """
    in_top50 = np.asarray(top50_indices) == rows[:, None]
    hit = in_top50.any(1)
    rank = np.full(len(rows), float(top50_indices.shape[1]), dtype=np.float32)
    rank[hit] = in_top50.argmax(1)[hit]
    in_top15 = forward_indices == rows[:, None]
    top15 = np.asarray(top50_similarities[:, : edge_scores.shape[1]])
    return {
        "own_sd_rank50": rank,
        "own_sd_in_top15": in_top15.any(1),
        "own_sd_rt": np.where(in_top15.any(1), (edge_scores * in_top15).sum(1), 0.0),
        "fit_sd": fit_sd,
        "fit_sd_minus_top1": fit_sd - top15[:, 0],
        "fit_sd_minus_mean50": fit_sd - np.asarray(top50_similarities).mean(1),
    }


def flow_columns(
    best: np.ndarray, image_row: np.ndarray, rank: np.ndarray, score: np.ndarray
) -> dict[str, np.ndarray]:
    """What the SD-only flow (stage-02 arm ``flow``: one SD picture per caption, no exit) did.

    ``image_row``, ``rank`` and ``score`` are the flow pairs in caption order (``[N]``); ``best``
    is the best round trip of each caption.
    """
    rows = np.arange(len(best))
    image_row = image_row.astype(np.int64)
    crowd = np.bincount(image_row, minlength=len(best))
    return {
        "flow_chosen_rank": rank.astype(np.int64),
        "flow_chosen_rt": score,
        "flow_loss": best - score,
        "flow_crowd": crowd[image_row],
        "flow_chosen_own": image_row == rows,
        "flow_own_pic_uses": crowd,  # how many captions the caption's own SD picture serves
    }


def hubness_columns(
    best: np.ndarray,
    forward_indices: np.ndarray,
    top50_indices: np.ndarray,
    reverse_top2: np.ndarray,
    config: SelectionConfig,
) -> dict[str, np.ndarray]:
    """How often a caption and its SD picture are retrieved, and by how poorly served captions.

    ``reverse_top2[p]`` are the two captions that retrieve picture ``p`` first. "Poor" captions
    have a best round trip below the ``poor_quantile`` of all captions; "need" is one minus the
    best round trip of a retrieving caption.
    """
    size = len(best)
    flat = forward_indices.reshape(-1)
    width = forward_indices.shape[1]
    need = 1.0 - best
    poor = (best < np.quantile(best, config.poor_quantile)).astype(np.float64)
    indegree15 = np.bincount(flat, minlength=size)
    indegree50 = np.zeros(size, np.int64)
    poor50 = np.zeros(size)
    for start, block in iter_blocks(top50_indices, config.chunk_rows):
        retrieved = block.reshape(-1)
        indegree50 += np.bincount(retrieved, minlength=size)
        poor50 += np.bincount(
            retrieved,
            weights=np.repeat(poor[start : start + len(block)], block.shape[1]),
            minlength=size,
        )
    return {
        "n2_caption_hub": np.bincount(np.asarray(reverse_top2).reshape(-1), minlength=size),
        "sdpic_indeg15": indegree15,
        "sdpic_need15": np.bincount(flat, weights=np.repeat(need, width), minlength=size)
        / np.maximum(indegree15, 1),
        "sdpic_poor15": np.bincount(flat, weights=np.repeat(poor, width), minlength=size),
        "sdpic_indeg50": indegree50,
        "sdpic_poor50": poor50,
    }


def neighbourhood_columns(
    best: np.ndarray, forward_indices: np.ndarray, *, theta: float
) -> dict[str, np.ndarray]:
    """Quality of the captions whose SD pictures this caption retrieves (their best round trip)."""
    neighbours = best[forward_indices]
    return {
        "nb_best_rt_mean": neighbours.mean(1),
        "nb_best_rt_min": neighbours.min(1),
        "nb_poor_share": (neighbours < theta).mean(1),
    }


# Runs of letters, digits and apostrophes of any alphabet (on lower-cased ASCII text these are the
# tokens of ``[a-z0-9']+``).
_TOKEN = re.compile(r"(?:[^\W_]|')+")


def rare_word_counts(num_captions: int, shares: tuple[float, float]) -> tuple[int, int]:
    """The two word-count thresholds of ``n_rare`` and ``n_very_rare``: a word is rare when it
    occurs at most ``max(1, floor(share x num_captions))`` times in the source's captions."""
    first, second = (max(1, math.floor(share * num_captions)) for share in shares)
    return first, second


def text_columns(
    texts: Sequence[str], rare_word_shares: tuple[float, float]
) -> dict[str, np.ndarray]:
    """Length, comma, word-frequency and duplicate statistics of every caption (lower-cased
    letter/digit/apostrophe tokens of any alphabet). Frequencies and rarity are measured against
    the whole corpus ``texts``; the rare-word thresholds are shares of its caption count."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(_TOKEN.findall(text.lower()))
    log_count = {word: np.log(count) for word, count in counts.items()}
    rare, very_rare = rare_word_counts(len(texts), rare_word_shares)
    duplicates = Counter(texts)
    out = {name: np.empty(len(texts), dtype=np.float64) for name in TEXT}
    for row, text in enumerate(texts):
        words = _TOKEN.findall(text.lower())
        logs = [log_count[word] for word in words]
        chars, count = len(text), len(words)
        values = (
            chars,
            count,
            len(set(words)),
            chars / max(count, 1),
            text.count(","),
            min(logs) if logs else 0,
            np.mean(logs) if logs else 0,
            sum(counts[word] <= rare for word in words),
            sum(counts[word] <= very_rare for word in words),
            duplicates[text],
        )
        for name, value in zip(TEXT, values, strict=True):
            out[name][row] = value
    return out
