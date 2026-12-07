"""The tables of the training data: the pairs of every arm, the captions by number of images and
the audit of the four caption sources.

Every number is a field of ``pairs``, ``audit``, ``audit_paired`` or ``exposure``, printed with
the decimals and in the order the paper's table of the same name has.
"""

from __future__ import annotations

from collections.abc import Sequence

from .errors import MissingCellError
from .latex import MISSING, heading, row
from .numbers import Format
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    CORE,
    MAIN,
    MAIN_CAPTIONER,
    NO_PRICE,
    ONE_IMAGE,
    PAPER_SOURCES,
    PCMNET,
    SYNC,
)
from .study import Need
from .table_arms import block_label, in_block, title, trained_arms
from .table_kit import (
    CONTROL_HEADING,
    MIDRULE,
    VARIANT_HEADING,
    alignment,
    audited,
    number,
    pick,
    shaded,
    source_title,
    table_of,
    tabular,
    written,
)

SHARE = Format(1, scale=100)  # a share as a plain percentage; the header says (%)


# ---- tab_s_pairing: the pairs of every arm -----------------------------------------------------


def tab_s_pairing(ctx: BuildContext) -> Built:
    """The statistics of the training pairs of every arm of the COCO profile: baselines (made by
    stage 02), the main arm with its variants (made by stage 04) and the control arms, in the
    registry's order."""
    pairs = table_of(ctx, "pairs")
    header = (
        "Method & Pairs & Pairs per caption & Images per caption & Distinct images & "
        "Effective images & "
        r"Largest reuse & $w^{\star}$ & Score & Pairs on re-rendered images (\%) \\"
    )
    lines = [header, MIDRULE]
    for arm in in_block(trained_arms()):
        if arm == NO_PRICE:  # the first of the variants
            lines += [MIDRULE, heading(10, VARIANT_HEADING)]
        if arm == ONE_IMAGE:  # the first of the control arms
            lines += [MIDRULE, heading(10, CONTROL_HEADING)]
        label = block_label(arm)
        found = pick("tab_s_pairing", pairs, label, "pairs", profile=COCO, arm=arm)
        cells = [
            number(found["pairs"], 0, thousands=True),
            number(found["pairs_per_caption"], 2),
            number(found["images_per_caption"], 2),
            number(found["unique_images"], 0, thousands=True),
            number(found["effective_images"], 0, thousands=True),
            number(found["max_reuse"], 0, thousands=True),
            MISSING if found["reuse_weight"] is None else number(found["reuse_weight"], 3),
            alignment(found),
            number(100.0 * found["render_pair_share"], 1),
        ]
        lines.append(shaded(arm, row([label, *cells])))
    return written("tab_s_pairing", tabular("l " + "c" * 9, lines))


# ---- tab_s_exposure: the captions by number of images ------------------------------------------


def tab_s_exposure(ctx: BuildContext) -> Built:
    """The share of the kept captions, of the training samples and of the long captions by the
    number of images a kept caption has, for SynC and the main arm."""
    exposure = table_of(ctx, "exposure")
    lines = [
        (
            r"Method & Images per caption & Captions (\%) & Training samples (\%) & "
            r"Long captions (\%) \\"
        ),
        MIDRULE,
    ]
    for position, arm in enumerate((SYNC, MAIN)):
        found = sorted(
            (item for item in exposure if item["profile"] == COCO and item["arm"] == arm),
            key=lambda item: item["pictures_per_caption"],
        )
        if not found:
            raise MissingCellError(
                "tab_s_exposure", title(arm), "Images per caption", where=f"no exposure of {arm}"
            )
        if position:
            lines.append(MIDRULE)
        for index, item in enumerate(found):
            long_share = item["share_long_captions"]
            cells = [
                number(item["pictures_per_caption"], 0),
                SHARE.printed(item["share_of_kept_captions"]),
                SHARE.printed(item["share_of_samples"]),
                MISSING if long_share is None else SHARE.printed(long_share),
            ]
            lines.append(shaded(arm, row([title(arm) if index == 0 else "", *cells])))
    return written("tab_s_exposure", tabular("l cccc", lines))


# ---- tab_v4_audit: the audit -------------------------------------------------------------------


def _difference(paired: Sequence[dict], label: str, source: str, key: str) -> str:
    """The paired difference of the main arm over the captions both sides rate (``--`` when fewer
    than two captions are shared, as the record says)."""
    found = pick(
        "tab_v4_audit", paired, label, source_title(source), profile=source, arm=MAIN, key=key
    )
    return MISSING if found["difference"] is None else number(found["difference"], 1, sign=True)


def tab_v4_audit(ctx: BuildContext) -> Built:
    """The Q-Judger score of the core arms' sampled pairs and of the main arm's pairs with a
    caption's own and a related caption's re-rendered image, in the four sources, and the paired
    difference of the main arm with SynC and with the source's own pairs."""
    audit, paired = table_of(ctx, "audit"), table_of(ctx, "audit_paired")
    sources = list(PAPER_SOURCES)
    lines = [
        "Training pairs & " + " & ".join(source_title(name) for name in sources) + r" \\",
        MIDRULE,
    ]
    rows = [(f"{title(arm)}, sampled pairs", arm, "sample") for arm in CORE] + [
        (f"{title(MAIN)}, caption with its own re-rendered image", MAIN, "render_own"),
        (f"{title(MAIN)}, caption with a related re-rendered image", MAIN, "render_other"),
    ]
    for label, arm, stratum in rows:
        cells = [audited(audit, "tab_v4_audit", arm, stratum, label, name) for name in sources]
        lines.append(shaded(arm, row([label, *cells])))
    lines.append(MIDRULE)
    for control, key in ((SYNC, "sample"), (PCMNET, f"sample:{PCMNET}")):
        label = rf"$\Delta$ {title(MAIN)} vs.\ {title(control)}, shared captions"
        lines.append(row([label, *[_difference(paired, label, name, key) for name in sources]]))
    return written("tab_v4_audit", tabular("l " + "c" * len(sources), lines))


def _needs(
    *profiles: str, benchmarks: tuple[str, ...] = (), extended: bool = False
) -> tuple[Need, ...]:
    return tuple(
        Need(profile, MAIN_CAPTIONER, CORE, benchmarks, extended=extended) for profile in profiles
    )


OUTPUTS = (
    Output(
        "tab_s_pairing",
        ("tables/tab_s_pairing.tex",),
        (Need(COCO, MAIN_CAPTIONER, trained_arms()),),
        (),
        tab_s_pairing,
    ),
    Output("tab_s_exposure", ("tables/tab_s_exposure.tex",), _needs(COCO), (), tab_s_exposure),
    Output("tab_v4_audit", ("tables/tab_v4_audit.tex",), _needs(*PAPER_SOURCES), (), tab_v4_audit),
)
