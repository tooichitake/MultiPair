"""Macros of the results: the CIDEr of the arms, their differences, the metrics of the main arm and
its comparison with the published numbers of other methods.

Every value is a three-seed mean of ``results_long`` (the readings of stage 06 at the chosen
windows) or a published number of ``literature.csv``; a difference is the difference of two such
means (CIDEr x100).
"""

from __future__ import annotations

from ..registry import METHOD_NAMES
from .macro_kit import (
    ARM,
    CIDER1,
    DOMAIN,
    F0,
    PCT0,
    cell,
    cider_macro,
    cited,
    derived,
    gain_macro,
    gains,
    key,
    score,
    used,
)
from .numbers import Format, Macro
from .paper_layout import (
    CORE,
    CROSS_DOMAIN,
    FULL,
    MAIN,
    NO_PRICE,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PCMNET,
    RANDOM,
    REDRAW,
    SETTINGS,
    SYNC,
    TESTS,
)


def _ciders() -> list[Macro]:
    macros = [cider_macro(profile, arm, domain) for profile, domain in SETTINGS for arm in CORE]
    macros += [
        cider_macro("coco", arm, domain)
        for arm in METHOD_NAMES
        if arm not in CORE and arm in ARM
        for domain in TESTS
    ]
    macros += [
        derived(
            f"cider{ARM[arm]}{key(profile, domain)}One",
            CIDER1,
            "value",
            score(profile, arm, domain),
        )
        for arm, profile, domain in (
            (MAIN, "coco", "coco"),
            (MAIN, "coco", "nocaps"),
            (MAIN, "coco", "nocaps-out"),
            (PCMNET, "coco", "nocaps-out"),
            (MAIN, "flickr30k", "flickr30k"),
        )
    ]
    macros += [
        derived(
            f"ciderViecap{ARM[arm]}{key('coco', domain)}One",
            CIDER1,
            "value",
            score("coco", arm, domain, captioner="viecap"),
        )
        for arm, domain in ((MAIN, "nocaps"), (SYNC, "coco"), (SYNC, "nocaps"))
    ]
    return macros


def _headline() -> list[Macro]:
    """The improvements over SynC in every setting (one and two decimals), and their range over
    the five cross-domain settings."""
    macros = [m for profile, domain in SETTINGS for m in gains(profile, domain, MAIN, SYNC)]
    macros += [  # the second captioner: the main arm minus SynC on each test set of the COCO source
        gain_macro("coco", domain, MAIN, SYNC, CIDER1, "One", captioner="viecap")
        for domain in ("coco", "flickr30k", "nocaps")
    ]
    operands = [used(f"gain{ARM[MAIN]}{ARM[SYNC]}{key(*setting)}One") for setting in CROSS_DOMAIN]
    macros.append(derived("gainCrossMin", CIDER1, "smallest", *operands))
    macros.append(derived("gainCrossMax", CIDER1, "largest", *operands))
    macros.append(derived("crossSettingCount", F0, "count", *operands))
    return macros


def _ablation() -> list[Macro]:
    """Differences between the COCO-trained arms on the three test sets, in the direction the text
    states them (the magnitude of "lower" is the other arm's minus ours)."""
    macros: list[Macro] = []
    for domain in TESTS:
        for subject, control in (
            (ON_POOL, SYNC),
            (NO_RENDERS, SYNC),
            (MAIN, ON_POOL),
            (MAIN, NO_RENDERS),
            (MAIN, NO_PRICE),
            (MAIN, RANDOM),
            (MAIN, FULL),
            (MAIN, REDRAW),
            (NO_PRICE, MAIN),
            (RANDOM, MAIN),
            (FULL, MAIN),
        ):
            macros += gains("coco", domain, subject, control)
        macros.append(gain_macro("coco", domain, REDRAW, NO_RENDERS, CIDER1, "One"))
        macros += [  # the control arm with the main arm's sampling and one image per caption
            gain_macro("coco", domain, subject, control, CIDER1, "One")
            for subject, control in ((MAIN, ONE_IMAGE), (ONE_IMAGE, ON_POOL), (ONE_IMAGE, SYNC))
        ]
    names = [f"gain{ARM[MAIN]}{ARM[NO_RENDERS]}{key('coco', d)}One" for d in TESTS]
    macros.append(derived("gainRenderMin", CIDER1, "smallest", *(used(n) for n in names)))
    macros.append(derived("gainRenderMax", CIDER1, "largest", *(used(n) for n in names)))
    macros += _one_component_sums()
    macros += _render_gain_share()
    return macros


def _one_component_sums() -> list[Macro]:
    """The two one-component steps from SynC added: re-rendered images on SynC's pairing and
    multi-image pairing on the original images, per test set."""
    return [
        derived(
            f"gainSingleSum{key('coco', domain)}One",
            CIDER1,
            "total",
            used(f"gain{ARM[NO_RENDERS]}{ARM[SYNC]}{key('coco', domain)}One"),
            used(f"gain{ARM[ON_POOL]}{ARM[SYNC]}{key('coco', domain)}One"),
        )
        for domain in TESTS
    ]


def _render_gain_share() -> list[Macro]:
    """On NoCaps, the share of the gain of re-rendering every caption that the main arm reaches."""
    return [
        gain_macro("coco", "nocaps", FULL, NO_RENDERS, CIDER1, "One"),
        derived(
            f"renderGainShare{DOMAIN['nocaps']}",
            PCT0,
            "share",
            used(f"gain{ARM[MAIN]}{ARM[NO_RENDERS]}{key('coco', 'nocaps')}One"),
            used(f"gain{ARM[FULL]}{ARM[NO_RENDERS]}{key('coco', 'nocaps')}One"),
        ),
    ]


def _over_published() -> list[Macro]:
    """The main arm minus the published numbers of other methods the text names, from the main
    arm's CIDEr as the in-domain table prints it (one decimal) and the published number."""

    def over(name: str, profile: str, label: str) -> Macro:
        published = cell(
            "literature",
            "value",
            table="indomain",
            label=label,
            captioner=None,
            setting=profile,
            metric="CIDEr",
        )
        return derived(name, Format(1), "points_over", score(profile, MAIN, profile), published)

    return [
        over("gainOursRecapCocoCocoOne", "coco", "ReCap"),
        over("gainOursNesFlickrFlickrOne", "flickr30k", "NES"),
    ]


def _over_original() -> list[Macro]:
    """The main arm and SynC over the source's own pairs on the source's own test set."""
    return [
        gain_macro(profile, profile, subject, PCMNET, CIDER1, "One")
        for subject in (MAIN, SYNC)
        for profile in ("coco", "flickr30k")
    ]


def _published() -> list[Macro]:
    """Published numbers of SynC, which the text sets against the reproductions."""
    sync = {"captioner": "PCM-Net", "label": "SynC", "metric": "CIDEr"}
    one = Format(1)
    return [
        cited("citedSyncCoco", one, table="indomain", setting="coco", **sync),
        cited("citedSyncFlickr", one, table="indomain", setting="flickr30k", **sync),
        cited("citedSyncCcmCoco", one, table="sources", setting="cc3m2coco", **sync),
        cited("citedSyncSsmCoco", one, table="sources", setting="ss1m2coco", **sync),
        derived(
            "gapSyncReproducedCoco",
            one,
            "points_under",
            used("citedSyncCoco"),
            score("coco", SYNC, "coco"),
        ),
        derived(
            "gapSyncReproducedFlickr",
            one,
            "points_under",
            used("citedSyncFlickr"),
            score("flickr30k", SYNC, "flickr30k"),
        ),
    ]


MACROS = [
    *_ciders(),
    *_headline(),
    *_over_original(),
    *_ablation(),
    *_published(),
    *_over_published(),
]
