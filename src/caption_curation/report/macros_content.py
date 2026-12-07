"""Macros of what the generated captions say and of the pairs behind them: the BLEU-4 and SPICE
differences of the arms of the component question, the SPICE categories of the main arm against
SynC and against the source's own pairs, the retained captions with an own image and how the arms
use the re-rendered images.

The SPICE parts are cells of ``spice_parts`` (points, the mean over the test images and seeds),
BLEU-4 a reading of ``results_long``, the own images and uses cells of ``render_use``.
"""

from __future__ import annotations

from .macro_kit import (
    ARM,
    CIDER1,
    F1,
    PCT1,
    PROFILE,
    cell,
    derived,
    key,
    record,
    score,
)
from .numbers import Macro
from .paper_layout import (
    FULL,
    MAIN,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PAPER_SOURCES,
    PCMNET,
    RANDOM,
    REDRAW,
    SYNC,
    TESTS,
)

CATEGORY = {
    "Object": "object",
    "Attribute": "attribute",
    "Color": "color",
    "Cardinality": "cardinality",
}
PART = {"precision": "precision", "recall": "recall", "f": "f"}


def _spice(profile: str, arm: str, benchmark: str, category: str, part: str, captioner="pcmnet"):
    return cell(
        "spice_parts",
        part,
        profile=profile,
        captioner=captioner,
        arm=arm,
        benchmark=benchmark,
        seed="mean",
        category=category,
    )


def _gap(name: str, fmt, subject, control) -> Macro:
    return derived(name, fmt, "difference", subject, control)


def _control_gaps() -> list[Macro]:
    """The main arm minus the one-image control (BLEU-4, SPICE precision and recall) and the
    control minus SynC's assignment on the extended pool (precision, recall, Color F), on each
    test set of the COCO-trained models."""
    macros: list[Macro] = []
    for test in TESTS:
        suffix = key("coco", test)
        names = f"{ARM[MAIN]}{ARM[ONE_IMAGE]}{suffix}"
        macros.append(
            _gap(
                f"bleuGain{names}",
                CIDER1,
                score("coco", MAIN, test, "Bleu_4"),
                score("coco", ONE_IMAGE, test, "Bleu_4"),
            )
        )
        for part in ("precision", "recall"):
            macros.append(
                _gap(
                    f"{part}Gain{names}",
                    F1,
                    _spice("coco", MAIN, test, "All", part),
                    _spice("coco", ONE_IMAGE, test, "All", part),
                )
            )
        names = f"{ARM[ONE_IMAGE]}{ARM[ON_POOL]}{suffix}"
        if test == "coco":  # SynC's assignment on the extended pool over the control: precision
            macros.append(
                _gap(
                    f"precisionLoss{names}",
                    F1,
                    _spice("coco", ON_POOL, test, "All", "precision"),
                    _spice("coco", ONE_IMAGE, test, "All", "precision"),
                )
            )
        for category, part, label in (
            ("All", "precision", "precision"),
            ("All", "recall", "recall"),
            ("Color", "f", "colorF"),
        ):
            macros.append(
                _gap(
                    f"{label}Gain{names}",
                    F1,
                    _spice("coco", ONE_IMAGE, test, category, part),
                    _spice("coco", ON_POOL, test, category, part),
                )
            )
    return macros


def _ladder() -> list[Macro]:
    """SynC minus the source's own pairs and the main arm minus SynC on COCO, by SPICE category (F),
    then the main arm minus SynC in the settings of the other captioner and sources."""
    macros: list[Macro] = []
    suffix = key("coco", "coco")
    for category, word in CATEGORY.items():
        for subject, control in ((SYNC, PCMNET), (MAIN, SYNC)):
            macros.append(
                _gap(
                    f"{word}FGain{ARM[subject]}{ARM[control]}{suffix}",
                    F1,
                    _spice("coco", subject, "coco", category, "f"),
                    _spice("coco", control, "coco", category, "f"),
                )
            )
    for captioner, profile, test in (
        ("viecap", "coco", "coco"),
        ("pcmnet", "flickr30k", "flickr30k"),
        ("pcmnet", "cc3m", "coco"),
        ("pcmnet", "ss1m", "coco"),
    ):
        prefix = "" if captioner == "pcmnet" else captioner.capitalize()
        for category in ("Color", "Object"):
            macros.append(
                _gap(
                    f"{CATEGORY[category]}FGain{prefix}{ARM[MAIN]}{ARM[SYNC]}{key(profile, test)}",
                    F1,
                    _spice(profile, MAIN, test, category, "f", captioner),
                    _spice(profile, SYNC, test, category, "f", captioner),
                )
            )
    return macros


def _own_images() -> list[Macro]:
    """The share of the retained captions that have an own image, for SynC, the main arm and
    multi-image pairing on the original images."""
    return [
        record(
            f"ownImageShare{ARM[arm]}Coco",
            PCT1,
            "render_use",
            "value",
            profile="coco",
            arm=arm,
            measure="own_image",
            group="kept",
        )
        for arm in (SYNC, MAIN, NO_RENDERS)
    ]


def _use() -> list[Macro]:
    """The retention of the poorly matched captions, the own images of the re-rendered captions,
    the re-rendered images paired with their own caption and the recall of the rarest objects."""
    macros: list[Macro] = []

    def use(name: str, profile: str, arm: str, measure: str, group: str) -> Macro:
        return record(
            name,
            PCT1,
            "render_use",
            "value",
            profile=profile,
            arm=arm,
            measure=measure,
            group=group,
        )

    for source in PAPER_SOURCES:
        for arm in (SYNC, MAIN):
            macros.append(
                use(
                    f"poorKept{ARM[arm]}{PROFILE[source]}",
                    source,
                    arm,
                    "retained",
                    "poorly_matched",
                )
            )
        for name, measure in (
            ("renderOwnPaired", "render_paired_own"),
            ("originalOwnPaired", "original_paired_own"),
        ):
            macros.append(
                use(f"{name}Ours{PROFILE[source]}", source, MAIN, measure, "rendered_kept")
            )
    macros += [
        use(f"secondOwn{ARM[arm]}Coco", "coco", arm, "render_paired_own", "renders")
        for arm in (MAIN, RANDOM, FULL, REDRAW)
    ]
    return macros


def _judge() -> list[Macro]:
    """The Q-Judger rating of the audit sample's captions under the main arm's pairs and the
    control's with one image per caption."""
    return [
        record(
            f"judgeCaptions{ARM[arm]}Coco", F1, "judge_controls", "mean", profile="coco", arm=arm
        )
        for arm in (MAIN, ONE_IMAGE)
    ]


def _sync_image() -> list[Macro]:
    """Among the retained captions with two or more of the main arm's images, the share whose
    SynC image is one of them."""
    return [
        record(
            "syncImageKeptOursCoco",
            PCT1,
            "render_use",
            "value",
            profile="coco",
            arm=MAIN,
            measure="sync_image_kept",
            group="two_or_more_images",
        )
    ]


MACROS = [*_control_gaps(), *_ladder(), *_own_images(), *_use(), *_judge(), *_sync_image()]
