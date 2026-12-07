"""The tables of the main arm's variants on COCO: the components (SynC up to the main arm, and the
control arm that keeps the main arm's sampling with one image per caption), the design choices
(the main arm and its variants) and the per-seed CIDEr of every one of them with the control arms
as a block of their own.

Every number is a reading of ``results_long`` (the CIDEr x100 of the main captioner at the windows
``evaluation.selection`` chose), a field of ``pairs`` (the largest reuse, the share of the pool's
pictures that are used, the distinct images per caption, the mean alignment score) or of
``selection`` (the share of the captions that the arm's pool re-renders and their mean alignment
gain). The rows are registry arms.
"""

from __future__ import annotations

from .latex import heading, row
from .numbers import Format
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    COMPONENT_ARMS,
    COMPONENT_CONTROL,
    CONTROLS,
    DESIGN_ARMS,
    MAIN_CAPTIONER,
    NO_PRICE,
    ONE_IMAGE,
    SEED_ARMS,
    TESTS,
)
from .study import Need
from .table_arms import block_label, in_block, title
from .table_kit import (
    CIDER,
    CONTROL_HEADING,
    MIDRULE,
    SEED_DECIMALS,
    VARIANT_HEADING,
    Readings,
    alignment,
    column_spec,
    grouped_header,
    mark,
    number,
    pick,
    seeds_of,
    shaded,
    source_title,
    table_of,
    tabular,
    written,
)

DECIMALS = 1  # decimals of the CIDEr of every table
SHARE = Format(0, scale=100)  # a share printed as a plain percentage (the header says "(%)")
PERCENT = Format(1, scale=100)
GAIN_DECIMALS = 3  # the mean alignment gain, a difference of cosines (0.014)
IMAGES_PER_CAPTION = r"\shortstack{Images\\per caption}"  # a two-line header of a narrow table


def _cider(
    readings: Readings, table: str, arm: str, label: str, domain: str, seed: str | int = "mean"
) -> float:
    return readings.points(
        table,
        label,
        source_title(domain),
        profile=COCO,
        captioner=MAIN_CAPTIONER,
        arm=arm,
        domain=domain,
        metric=CIDER.native,
        seed=seed,
    )


def tab_components(ctx: BuildContext) -> Built:
    """SynC, the two one-component steps and the main arm, then the control arm with the main arm's
    sampling and one image per caption: the distinct images per retained caption, the mean
    alignment score of the pairs and the CIDEr on the three test sets, the best CIDEr of each
    column in bold."""
    readings = Readings.of(table_of(ctx, "results_long"))
    pairs = table_of(ctx, "pairs")
    arms = (*COMPONENT_ARMS, COMPONENT_CONTROL)
    values = [
        [_cider(readings, "tab_components", arm, title(arm), domain) for domain in TESTS]
        for arm in arms
    ]
    cells = mark(values, DECIMALS, second=False)
    header = ["Method", IMAGES_PER_CAPTION, "Score", *(source_title(domain) for domain in TESTS)]
    lines = [" & ".join(header) + r" \\", MIDRULE]
    for arm, scores in zip(arms, cells, strict=True):
        if arm == COMPONENT_CONTROL:
            lines.append(MIDRULE)
        found = pick(
            "tab_components", pairs, title(arm), "Images per caption", profile=COCO, arm=arm
        )
        counts = [number(found["images_per_caption"], 2), alignment(found)]
        lines.append(shaded(arm, row([block_label(arm), *counts, *scores])))
    return written("tab_components", tabular("l cc " + "c" * len(TESTS), lines))


def tab_design(ctx: BuildContext) -> Built:
    """The main arm and its variants: the share of the captions the pool re-renders, the mean
    alignment gain of those renders (in the cosine's own unit, as the gain figure), the share of the
    pool's pictures the pairs use, the largest number of pairs on one image and the CIDEr on the
    three test sets, the best of each column in bold."""
    readings = Readings.of(table_of(ctx, "results_long"))
    pairs, selection = table_of(ctx, "pairs"), table_of(ctx, "selection")
    header = [
        "Variant",
        r"Re-rendered (\%)",
        "Alignment gain",
        r"Pool images used (\%)",
        "Largest reuse",
        *map(source_title, TESTS),
    ]
    lines = [" & ".join(header) + r" \\", MIDRULE]
    labels = [title(arm) for arm in DESIGN_ARMS]
    values = [
        [_cider(readings, "tab_design", arm, label, domain) for domain in TESTS]
        for arm, label in zip(DESIGN_ARMS, labels, strict=True)
    ]
    scores = mark(values, DECIMALS, second=False)
    for arm, label, cider in zip(DESIGN_ARMS, labels, scores, strict=True):
        chosen = pick(
            "tab_design", selection, label, "Re-rendered", profile=COCO, arm=arm, group="all"
        )
        used = pick("tab_design", pairs, label, "Used", profile=COCO, arm=arm)
        cells = [
            SHARE.printed(chosen["recipe_share"]),
            number(chosen["group_mean_gain"], GAIN_DECIMALS),
            PERCENT.printed(used["pool_used_share"]),
            number(used["max_reuse"], 0, thousands=True),
            *cider,
        ]
        lines.append(shaded(arm, row([label, *cells])))
    return written("tab_design", tabular("l cccc " + "c" * len(TESTS), lines))


def tab_s_seeds_ablation(ctx: BuildContext) -> Built:
    """The CIDEr of every COCO arm for each seed on the three test sets (two decimals), at the
    window each seed chose (the rows of the two tables above and the source's own pairs, the
    control arms as the last block)."""
    readings = Readings.of(table_of(ctx, "results_long"))
    seeds = seeds_of(ctx)
    groups = [
        (source_title(domain), [f"Seed {position}" for position in range(1, len(seeds) + 1)])
        for domain in TESTS
    ]
    width = 1 + len(TESTS) * len(seeds)
    lines = grouped_header("Method", groups)
    for arm in in_block((*SEED_ARMS, *CONTROLS)):
        if arm == NO_PRICE:  # the first of the variants
            lines += [MIDRULE, heading(width, VARIANT_HEADING)]
        if arm == ONE_IMAGE:  # the first of the control arms
            lines += [MIDRULE, heading(width, CONTROL_HEADING)]
        cells = [
            number(
                _cider(readings, "tab_s_seeds_ablation", arm, block_label(arm), domain, seed),
                SEED_DECIMALS,
            )
            for domain in TESTS
            for seed in seeds
        ]
        lines.append(shaded(arm, row([block_label(arm), *cells])))
    return written("tab_s_seeds_ablation", tabular(column_spec([len(seeds)] * len(TESTS)), lines))


def _needs(arms: tuple[str, ...]) -> tuple[Need, ...]:
    return (Need(COCO, MAIN_CAPTIONER, arms, TESTS, metrics=(CIDER.native,)),)


OUTPUTS = (
    Output(
        "tab_components",
        ("tables/tab_components.tex",),
        _needs((*COMPONENT_ARMS, COMPONENT_CONTROL)),
        (),
        tab_components,
    ),
    Output("tab_design", ("tables/tab_design.tex",), _needs(DESIGN_ARMS), (), tab_design),
    Output(
        "tab_s_seeds_ablation",
        ("tables/tab_s_seeds_ablation.tex",),
        _needs((*SEED_ARMS, *CONTROLS)),
        (),
        tab_s_seeds_ablation,
    ),
)
