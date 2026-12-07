"""The registered picks of the example figures, as typed rules.

``examples.json`` of the inputs folder names six figures: the teaser (a caption by its row), the
selected test images (named by image id, each with a reason, optionally the word that picks its
reference and whether it is a failure case, and the filters of the captions, optionally with the
CIDEr margin the images meet in every seed) and four figures drawn by a rule (a seed, a count and
filters) from a pool the rule names; the training pairs of the supplement are drawn by one rule in
each caption source it names (the count per source). This module checks that
the figures are the six this report draws, that every rule has the filters its figure needs and no
other, and returns them as values; ``examples`` draws them. A typo in a filter is an error, not a
rule that silently picks from a different pool.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import BadInputError
from .examples_table import draw

TEASER = "teaser"
CAPTIONS = "qualitative_captions"
SELECTED = "qualitative_selected"
TRAINING_PAIRS = "qualitative_training_pairs"
TRAINING_PAIRS_SOURCES = "qualitative_training_pairs_sources"  # the supplement's four sources
RERENDERED = "qualitative_rerendered"
FIGURES = (TEASER, CAPTIONS, SELECTED, TRAINING_PAIRS, TRAINING_PAIRS_SOURCES, RERENDERED)
RELATED_PICTURE = "with an own and a related picture"  # the pool of the training-pairs figure
IN_RENDER_SET = "in the render set"  # the pool of the re-rendered figure
HALLUCINATED = "chair__hallucinated"  # the record the unsupported words are read from
WIN, FAILURE = "win", "failure"  # the outcome of a named example (the column ``outcome``)
ID_KEYS = {"image_id", "reason", "reference_word", "failure"}  # what an id of a named figure has
CIDER_MARGIN = "cider_margin"  # the filter of named test images: their CIDEr margin (x100)


@dataclass(frozen=True)
class Drawn:
    """Test images drawn by a seed and a count from those of the split."""

    seed: int
    count: int

    def indices(self, images: Sequence[Mapping[str, Any]], name: str) -> list[int]:
        return draw(range(len(images)), self.seed, self.count, what=name)

    def reference(self, example: int, references: Sequence[str]) -> str:
        """The first reference."""
        return references[0].strip()

    def outcome(self, example: int) -> str | None:
        return None


@dataclass(frozen=True)
class Named:
    """Test images named by their image ids, each with the word that picks its reference (the
    first reference that has the word; none: the first reference) and whether it is shown as a
    failure case. ``cider_margin`` (CIDEr x100, the filter of the registered rule) is the least
    the per-image CIDEr of the main arm exceeds SynC's (a win) or falls short of it (a failure)
    by at the chosen window of every seed; ``examples`` checks it."""

    image_ids: tuple[str, ...]
    reference_words: tuple[str | None, ...]
    failures: tuple[bool, ...]
    cider_margin: int | None = None

    def indices(self, images: Sequence[Mapping[str, Any]], name: str) -> list[int]:
        position = {record["image_id"]: index for index, record in enumerate(images)}
        absent = [image for image in self.image_ids if image not in position]
        if absent:
            raise BadInputError(
                "examples.json",
                f"{name}: the benchmark split has no image {absent[:3]}",
                repair="Name image ids of the benchmark split's table (images.jsonl)",
            )
        return [position[image] for image in self.image_ids]

    def reference(self, example: int, references: Sequence[str]) -> str:
        """The first reference that names the word of the example (as a word, singular or
        plural), else the first reference when the example has no word."""
        word = self.reference_words[example]
        if word is None:
            return references[0].strip()
        pattern = re.compile(rf"\b{re.escape(word)}(?:s|es)?\b", re.IGNORECASE)
        for text in references:
            if pattern.search(text):
                return text.strip()
        raise BadInputError(
            "examples.json",
            f"no reference of {self.image_ids[example]} has the word {word!r}",
            repair="Name a word that one of the image's references has, or none",
        )

    def outcome(self, example: int) -> str:
        return FAILURE if self.failures[example] else WIN


@dataclass(frozen=True)
class CaptionPick:
    """Test images (``images``: drawn or named) with a reference and the captions of some arms at
    one fit's chosen window."""

    images: Drawn | Named
    benchmark: str
    split: str
    fit_seed: int
    arms: tuple[str, ...]
    marks: bool


@dataclass(frozen=True)
class PairPick:
    """Random captions of an arm's pairs (``pool`` is ``RELATED_PICTURE`` or ``IN_RENDER_SET``):
    ``count`` of them drawn with ``seed`` from the pool of the COCO study, or, when ``sources``
    names caption sources, ``count`` from the pool of each of them, each drawn with ``seed``."""

    seed: int
    count: int
    arm: str
    pool: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Picks:
    """The six figures of the examples file."""

    teaser: int  # the caption row of the teaser
    captions: CaptionPick
    selected: CaptionPick
    training_pairs: PairPick
    training_pairs_sources: PairPick
    rerendered: PairPick


def _fail(path: str, problem: str) -> BadInputError:
    return BadInputError(
        path,
        problem,
        repair="Write the figure as the report's examples schema registers it (report/"
        "examples_rules.py)",
    )


def _filters(path: str, name: str, rule: dict, allowed: set[str], required: set[str]) -> dict:
    filters = rule.get("filters")
    if not isinstance(filters, dict):
        raise _fail(path, f"{name}: filters are missing")
    unknown = sorted(set(filters) - allowed)
    missing = sorted(required - set(filters))
    if unknown or missing:
        raise _fail(
            path, f"{name}: the filters {unknown} are not known, the filters {missing} are missing"
        )
    return filters


def _caption_pick(path: str, name: str, figure: dict) -> CaptionPick:
    """A caption figure: a ``rule`` (seed, count, filters) or ``ids`` (image ids, each with its
    reason, optionally ``reference_word`` and ``failure``) with filters."""
    ids = figure.get("ids")
    allowed = {"benchmark", "split", "fit_seed", "arms", "unsupported_words"}
    if ids is None:
        rule = figure["rule"]
        filters = _filters(path, name, rule, allowed, allowed - {"unsupported_words"})
        images: Drawn | Named = Drawn(rule["seed"], rule["count"])
    else:
        if not all(isinstance(item.get("image_id"), str) for item in ids):
            raise _fail(path, f"{name}: every id is an image_id")
        names = tuple(item["image_id"] for item in ids)
        if len(set(names)) != len(names):
            raise _fail(path, f"{name}: an image is named twice")
        unknown = sorted({key for item in ids for key in item} - ID_KEYS)
        words = tuple(item.get("reference_word") for item in ids)
        failures = tuple(item.get("failure", False) for item in ids)
        if unknown or not all(word is None or isinstance(word, str) for word in words):
            raise _fail(path, f"{name}: an id has the keys {sorted(ID_KEYS)}, not {unknown}")
        if not all(isinstance(flag, bool) for flag in failures):
            raise _fail(path, f"{name}: failure is true or false")
        filters = _filters(
            path, name, figure, allowed | {CIDER_MARGIN}, allowed - {"unsupported_words"}
        )
        margin = filters.get(CIDER_MARGIN)
        if margin is not None and not (type(margin) is int and margin >= 0):
            raise _fail(path, f"{name}: {CIDER_MARGIN} is a whole number of CIDEr points")
        images = Named(names, words, failures, margin)
    arms = filters["arms"]
    if not (isinstance(arms, list) and arms and all(isinstance(arm, str) for arm in arms)):
        raise _fail(path, f"{name}: arms is a list of arm ids")
    if not isinstance(filters["fit_seed"], int):
        raise _fail(path, f"{name}: fit_seed is a training seed")
    if filters.get("unsupported_words", HALLUCINATED) != HALLUCINATED:
        raise _fail(path, f"{name}: unsupported_words is {HALLUCINATED!r} (the CHAIR record)")
    return CaptionPick(
        images,
        filters["benchmark"],
        filters["split"],
        filters["fit_seed"],
        tuple(arms),
        "unsupported_words" in filters,
    )


def _pair_pick(path: str, name: str, rule: dict, pool: str, *, sources: bool = False) -> PairPick:
    """A rule over an arm's captions; with ``sources`` the rule also names the caption sources it
    draws from (a list of distinct source names, in the order of the figure)."""
    keys = {"arm", "captions"} | ({"sources"} if sources else set())
    filters = _filters(path, name, rule, keys, keys)
    if filters["captions"] != pool or not isinstance(filters["arm"], str):
        raise _fail(path, f"{name}: the captions are {pool!r} of one arm, not {filters!r}")
    named = filters.get("sources", [])
    if sources and not (
        isinstance(named, list)
        and named
        and all(isinstance(item, str) for item in named)
        and len(set(named)) == len(named)
    ):
        raise _fail(path, f"{name}: sources is a list of distinct caption sources")
    return PairPick(rule["seed"], rule["count"], filters["arm"], pool, tuple(named))


def picks(document: dict[str, Any], path: str) -> Picks:
    """The six figures of an examples document (already checked by ``inputs.examples``)."""
    figures = document["figures"]
    absent = [name for name in FIGURES if name not in figures]
    if absent:
        raise _fail(path, f"the figures {absent} are missing; the report draws {list(FIGURES)}")
    ids = figures[TEASER].get("ids")
    if not ids or len(ids) != 1 or not isinstance(ids[0].get("caption_row"), int):
        raise _fail(path, f"{TEASER}: one id, a caption_row")
    for name in (CAPTIONS, TRAINING_PAIRS, TRAINING_PAIRS_SOURCES, RERENDERED):
        if "rule" not in figures[name]:
            raise _fail(path, f"{name}: a rule (seed, count, filters), not ids")
    if "ids" not in figures[SELECTED]:
        raise _fail(path, f"{SELECTED}: image ids with reasons and filters, not a rule")
    captions = _caption_pick(path, CAPTIONS, figures[CAPTIONS])
    selected = _caption_pick(path, SELECTED, figures[SELECTED])
    return Picks(
        ids[0]["caption_row"],
        captions,
        selected,
        _pair_pick(path, TRAINING_PAIRS, figures[TRAINING_PAIRS]["rule"], RELATED_PICTURE),
        _pair_pick(
            path,
            TRAINING_PAIRS_SOURCES,
            figures[TRAINING_PAIRS_SOURCES]["rule"],
            RELATED_PICTURE,
            sources=True,
        ),
        _pair_pick(path, RERENDERED, figures[RERENDERED]["rule"], IN_RENDER_SET),
    )
