"""The tables of the readings of our own arms: the second captioner in the main text (CIDEr and
SPICE) and in the supplement (five metrics), the per-seed readings of the core arms in the
settings of the other sources and of the second captioner and the five metrics of every COCO arm.

Every number of ours is a reading of ``results_long``: the mean over the seeds, or one seed's, at
the windows ``evaluation.selection`` chose, in points (x100). The rows are registry arms, labelled
by their titles; the published rows of the second captioner are rows of ``literature.csv``.
"""

from __future__ import annotations

from .latex import heading, row
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    CORE,
    MAIN_CAPTIONER,
    PCMNET,
    SECOND_CAPTIONER,
    SEED_SETTINGS,
    TESTS,
)
from .study import Need
from .table_arms import (
    captioner_title,
    plus,
    refinement,
    title,
)
from .table_kit import (
    ARROW,
    CIDER,
    MEAN_DECIMALS,
    METRICS,
    MIDRULE,
    SEED_DECIMALS,
    Metric,
    Readings,
    column_spec,
    grouped_header,
    mark,
    number,
    seeds_of,
    shaded,
    source_title,
    table_of,
    tabular,
    written,
)

MAIN_TEXT_METRICS = (CIDER, METRICS[4])  # CIDEr and SPICE: the columns of the main text


def _second_captioner(ctx: BuildContext, name: str, metrics: tuple[Metric, ...]) -> Built:
    """The second captioner on the three test sets of the COCO-trained models, the ``metrics`` of
    each: our core arms with the same recipe as the main captioner's, the best number of a column
    in bold."""
    readings = Readings.of(table_of(ctx, "results_long"))
    groups = [(source_title(domain), [item.header for item in metrics]) for domain in TESTS]
    values = [
        [
            readings.points(
                name,
                f"{captioner_title(SECOND_CAPTIONER)}: {title(arm)}",
                f"{source_title(domain)} {item.header}",
                profile=COCO,
                captioner=SECOND_CAPTIONER,
                arm=arm,
                domain=domain,
                metric=item.native,
            )
            for domain in TESTS
            for item in metrics
        ]
        for arm in CORE
    ]
    cells = mark(values, 1, second=False)
    body: list[str] = []
    for arm, line in zip(CORE, cells, strict=True):
        label = captioner_title(SECOND_CAPTIONER) if arm == PCMNET else refinement(arm)
        body.append(shaded(arm, row([label, *line])))
    lines = grouped_header("Method", groups) + body
    return written(name, tabular(column_spec([len(metrics)] * len(TESTS)), lines))


def tab_viecap(ctx: BuildContext) -> Built:
    """The second captioner's CIDEr and SPICE on the three test sets (one column wide)."""
    return _second_captioner(ctx, "tab_viecap", MAIN_TEXT_METRICS)


def tab_s_viecap(ctx: BuildContext) -> Built:
    """The second captioner's five metrics in one column: a block of the three core arms for each
    test set (the best of a metric in a block in bold)."""
    name = "tab_s_viecap"
    readings = Readings.of(table_of(ctx, "results_long"))
    width = 1 + len(METRICS)
    lines = ["Method & " + " & ".join(item.header for item in METRICS) + r" \\", MIDRULE]
    for position, domain in enumerate(TESTS):
        values = [
            [
                readings.points(
                    name,
                    f"{captioner_title(SECOND_CAPTIONER)}: {title(arm)}",
                    f"{source_title(domain)} {item.header}",
                    profile=COCO,
                    captioner=SECOND_CAPTIONER,
                    arm=arm,
                    domain=domain,
                    metric=item.native,
                )
                for item in METRICS
            ]
            for arm in CORE
        ]
        lines += [MIDRULE] if position else []
        lines.append(heading(width, source_title(domain)))
        for arm, cells in zip(CORE, mark(values, 1, second=False), strict=True):
            label = captioner_title(SECOND_CAPTIONER) if arm == PCMNET else refinement(arm)
            lines.append(shaded(arm, row([label, *cells])))
    return written(name, tabular("l " + "c" * len(METRICS), lines))


def tab_s_seeds(ctx: BuildContext) -> Built:
    """The CIDEr of the core arms for each seed (two decimals) and the mean (one), in every setting
    of the paper that ``tab_s_seeds_ablation`` does not list: the main captioner trained on the
    other sources, then the second captioner on the tests of the COCO profile."""
    readings = Readings.of(table_of(ctx, "results_long"))
    seeds = seeds_of(ctx)
    width = 2 + len(seeds) + 1
    lines = [
        "Setting & Method & "
        + " & ".join(f"Seed {position}" for position in range(1, len(seeds) + 1))
        + r" & Mean \\",
        MIDRULE,
    ]
    block = None
    for captioner, profile, domain in SEED_SETTINGS:
        if captioner != block:
            lines += [MIDRULE] if block else []
            lines.append(heading(width, captioner_title(captioner)))
        else:
            lines.append(MIDRULE)
        block = captioner
        setting = ARROW.format(source_title(profile), source_title(domain))
        for index, arm in enumerate(CORE):
            cells = [
                number(
                    readings.points(
                        "tab_s_seeds",
                        plus(arm),
                        f"{setting}, seed {seed}",
                        profile=profile,
                        captioner=captioner,
                        arm=arm,
                        domain=domain,
                        metric=CIDER.native,
                        seed=seed,
                    ),
                    MEAN_DECIMALS if seed == "mean" else SEED_DECIMALS,
                )
                for seed in (*seeds, "mean")
            ]
            named = arm == PCMNET and captioner != MAIN_CAPTIONER  # as tab_viecap names it
            label = captioner_title(captioner) if named else plus(arm)
            lines.append(shaded(arm, row([setting if index == 0 else "", label, *cells])))
    return written("tab_s_seeds", tabular("ll " + "c" * (len(seeds) + 1), lines))


FIVE = tuple(item.native for item in METRICS)
TEXT_NATIVE = tuple(item.native for item in MAIN_TEXT_METRICS)
OUTPUTS = (
    Output(
        "tab_viecap",
        ("tables/tab_viecap.tex",),
        (Need(COCO, SECOND_CAPTIONER, CORE, TESTS, metrics=TEXT_NATIVE),),
        (),
        tab_viecap,
    ),
    Output(
        "tab_s_viecap",
        ("tables/tab_s_viecap.tex",),
        (Need(COCO, SECOND_CAPTIONER, CORE, TESTS, metrics=FIVE),),
        (),
        tab_s_viecap,
    ),
    Output(
        "tab_s_seeds",
        ("tables/tab_s_seeds.tex",),
        tuple(
            Need(profile, captioner, CORE, (domain,), metrics=(CIDER.native,))
            for captioner, profile, domain in SEED_SETTINGS
        ),
        (),
        tab_s_seeds,
    ),
)
