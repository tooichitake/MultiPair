"""The tables of the four caption sources: the training pairs of SynC and the main arm in each
source with the Q-Judger score of the core arms and the CIDEr gains on the source's own test set
(``tab_pairs_sources``), and the settings the rules derive from each source's own data
(``tab_s_derived``).

Every number is a field of ``pairs``, ``exposure``, ``audit``, ``selection`` or
``results_long``; the rows are the paper's, the columns the sources in the paper's order.
"""

from __future__ import annotations

from collections.abc import Callable

from .latex import heading, row
from .numbers import Format, difference
from .outputs import BuildContext, Built, Output, Row
from .paper_layout import (
    CORE,
    MAIN,
    MAIN_CAPTIONER,
    OWN_TEST,
    PAPER_SOURCES,
    PCMNET,
    SYNC,
)
from .study import Need
from .table_arms import title
from .table_kit import (
    CIDER,
    MIDRULE,
    Readings,
    audited,
    number,
    pick,
    source_title,
    table_of,
    tabular,
    written,
)

PERCENT1 = Format(1, scale=100)  # a share as a plain percentage; the label says (%)
SOURCES = list(PAPER_SOURCES)
COLUMNS = "l " + "c" * len(PAPER_SOURCES)


def _cells(table: str, label: str, make: Callable[[str], str]) -> str:
    """One row of the table: the label and the cell of each source."""
    return row([label, *[make(source) for source in SOURCES]])


def tab_pairs_sources(ctx: BuildContext) -> Built:
    """The pairs SynC and the main arm make of each source's captions, the Q-Judger score of the
    three core arms and the CIDEr gain of each refinement on the source's own test set: one
    quantity per block, a row per method (the pool share of SynC and the main arm, the images per
    caption and the captions with one image of the main arm)."""
    name = "tab_pairs_sources"
    pairs, exposure = table_of(ctx, "pairs"), table_of(ctx, "exposure")
    audit = table_of(ctx, "audit")
    readings = Readings.of(table_of(ctx, "results_long"))

    def pair(source: str, arm: str, label: str) -> Row:
        return pick(name, pairs, label, source_title(source), profile=source, arm=arm)

    def gain(source: str, subject: str, control: str, label: str) -> str:
        scores = [
            readings.points(
                name,
                label,
                source_title(source),
                profile=source,
                captioner=MAIN_CAPTIONER,
                arm=arm,
                domain=OWN_TEST[source],
                metric=CIDER.native,
            )
            for arm in (subject, control)
        ]
        return number(difference(*scores, Format(1)), 1, sign=True)

    def single(source: str) -> str:
        found = pick(
            name,
            exposure,
            r"Captions with one image (\%)",
            source_title(source),
            profile=source,
            arm=MAIN,
            pictures_per_caption=1,
        )
        return PERCENT1.printed(found["share_of_kept_captions"])

    width = 1 + len(SOURCES)
    used = r"Pool images used (\%)"
    lines = [
        row(["", *map(source_title, SOURCES)]),
        MIDRULE,
        heading(width, used),
        *[
            _cells(
                name,
                title(arm),
                lambda s, arm=arm: PERCENT1.printed(pair(s, arm, used)["pool_used_share"]),
            )
            for arm in (SYNC, MAIN)
        ],
        heading(width, "Images per caption"),
        _cells(
            name,
            title(MAIN),
            lambda s: number(pair(s, MAIN, "Images per caption")["images_per_caption"], 2),
        ),
        heading(width, r"Captions with one image (\%)"),
        _cells(name, title(MAIN), single),
        MIDRULE,
        heading(width, "Q-Judger score"),
        *[
            _cells(
                name,
                title(arm),
                lambda s, arm=arm: audited(audit, name, arm, "sample", title(arm), s),
            )
            for arm in CORE
        ],
        MIDRULE,
        heading(width, "CIDEr gain on the main test set"),
        *[
            _cells(
                name,
                f"{title(subject)} over {title(control)}",
                lambda s, subject=subject, control=control: gain(
                    s, subject, control, f"{title(subject)} over {title(control)}"
                ),
            )
            for subject, control in ((SYNC, PCMNET), (MAIN, SYNC))
        ],
    ]
    return written(name, tabular(COLUMNS, lines))


# ---- the settings derived from each source -----------------------------------------------------


def tab_s_derived(ctx: BuildContext) -> Built:
    """The settings the rules derive from each caption source's own data: the reuse weight, the
    lowest retained score, the minimum words of a long caption and the leave-one-out R^2 of the
    gain predictor."""
    name = "tab_s_derived"
    pairs, selection = table_of(ctx, "pairs"), table_of(ctx, "selection")

    def pair(source: str, label: str) -> Row:
        return pick(name, pairs, label, source_title(source), profile=source, arm=MAIN)

    def chosen(source: str, label: str) -> Row:
        return pick(
            name, selection, label, source_title(source), profile=source, arm=MAIN, group="all"
        )

    lines = [
        row(["", *map(source_title, SOURCES)]),
        MIDRULE,
        _cells(
            name,
            r"Admissibility threshold $\tau_0$",
            lambda s: number(pair(s, "threshold")["min_score"], 3),
        ),
        _cells(
            name, r"Lowest retained score $\tau$", lambda s: number(pair(s, "tau")["cut_score"], 3)
        ),
        _cells(
            name, r"Reuse weight $w^{\star}$", lambda s: number(pair(s, "w")["reuse_weight"], 3)
        ),
        _cells(
            name,
            r"Minimum words $\ell$ of a long caption",
            lambda s: number(chosen(s, "k")["long_caption_min_words"], 0),
        ),
        _cells(
            name,
            r"Leave-one-out $R^{2}$ of the gain predictor",
            lambda s: number(chosen(s, "r2")["loo_r2"], 2),
        ),
    ]
    return written(name, tabular(COLUMNS, lines))


OUTPUTS = (
    Output(
        "tab_pairs_sources",
        ("tables/tab_pairs_sources.tex",),
        tuple(
            Need(source, MAIN_CAPTIONER, CORE, (OWN_TEST[source],), metrics=(CIDER.native,))
            for source in SOURCES
        ),
        (),
        tab_pairs_sources,
    ),
    Output(
        "tab_s_derived",
        ("tables/tab_s_derived.tex",),
        tuple(Need(source, MAIN_CAPTIONER, (MAIN,)) for source in SOURCES),
        (),
        tab_s_derived,
    ),
)
