"""Tables 1 to 3 of the paper: our reproduction next to the published numbers of other methods.

``tab_indomain`` (COCO and Flickr30k, five metrics), ``tab_crossdomain`` (COCO to Flickr30k,
Flickr30k to COCO and COCO to NoCaps) and ``tab_sources`` (CC3M and SS1M to COCO). The rows of the
other methods are those of ``literature.csv`` of the table, in its order and its groups, without the
published rows of the baseline and of SynC (our own arms appear once, with our value; the published
values are in ``tab_reproduction``). Our three rows follow them without a rule; they are the core
arms of the registry (``paper_layout.CORE``) read from ``results_long``. A published row of another
method trained on our baseline captioner (an indented row of ``literature.csv``) is not printed
beside our rows, whose recipe differs; such a row in a table of this module is an error. In every
column the best number over all rows is bold and the second best underlined (``table_kit.mark``);
a number the literature does not report is ``--``, a number of ours that the readings lack is an
error. The main arm's row carries the mark of a second text-to-image model in the tables whose
other rows train on images of one generator (``Layout.main_mark``).
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import BadInputError
from .inputs import LITERATURE
from .latex import MISSING, SECOND_GENERATOR, heading, row
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, CORE, MAIN, MAIN_CAPTIONER, PAPER_SOURCES, PCMNET, SYNC
from .study import Need
from .table_arms import refinement
from .table_kit import (
    CIDER,
    METRICS,
    MIDRULE,
    Metric,
    Published,
    Readings,
    column_spec,
    grouped_header,
    mark,
    metric,
    number,
    published_rows,
    shaded,
    source_title,
    table_of,
    tabular,
    written,
)

FLICKR, CC3M, SS1M = PAPER_SOURCES[1:]
NOCAPS = "nocaps"


@dataclass(frozen=True)
class Column:
    """A column: the setting and metric of the published numbers and the profile and domain of our
    reading (``header`` replaces the metric's, for the NoCaps subsets)."""

    setting: str
    metric: Metric
    profile: str
    domain: str
    header: str = ""


@dataclass(frozen=True)
class Group:
    title: str  # the group's header, as LaTeX
    columns: tuple[Column, ...]


@dataclass(frozen=True)
class Layout:
    """A table: its literature table, its column groups and the headings of the published groups
    (by the ``group`` of ``literature.csv``; a group without one has no heading)."""

    name: str
    table: str
    groups: tuple[Group, ...]
    headings: dict[str, str]
    own_marks_only: bool = False  # bold among our own rows only, no second-best mark
    main_mark: str = ""  # the mark after the main arm's row label


def _columns(setting: str, names: tuple[str, ...], profile: str, domain: str) -> tuple[Column, ...]:
    return tuple(Column(setting, metric(name), profile, domain) for name in names)


FIVE = tuple(item.published for item in METRICS)
FOUR = ("BLEU-4", "METEOR", "CIDEr", "SPICE")  # the cross-domain tables have no ROUGE-L
ARROW = r"{} $\Rightarrow$ {}"
# The cite keys of the published rows of the arms the paper trains itself (a cite key is the
# registry id of the arm: the baseline and SynC).
OWN_CITES = (PCMNET, SYNC)

INDOMAIN = Layout(
    "tab_indomain",
    "indomain",
    (
        Group(source_title(COCO), _columns(COCO, FIVE, COCO, COCO)),
        Group(source_title(FLICKR), _columns(FLICKR, FIVE, FLICKR, FLICKR)),
    ),
    {"text_only": "Text-only training", "synthetic": "Training on synthetic images"},
    main_mark=SECOND_GENERATOR,
)
CROSSDOMAIN = Layout(
    "tab_crossdomain",
    "crossdomain",
    (
        Group(
            ARROW.format(source_title(COCO), source_title(FLICKR)),
            _columns("coco2flickr", FOUR, COCO, FLICKR),
        ),
        Group(
            ARROW.format(source_title(FLICKR), source_title(COCO)),
            _columns("flickr2coco", FOUR, FLICKR, COCO),
        ),
        Group(
            ARROW.format(source_title(COCO), source_title(NOCAPS)) + " (C)",
            tuple(
                Column(f"nocaps_{subset}", CIDER, COCO, domain, header)
                for subset, domain, header in (
                    ("in", "nocaps-in", "In"),
                    ("near", "nocaps-near", "Near"),
                    ("out", "nocaps-out", "Out"),
                    ("all", NOCAPS, "All"),
                )
            ),
        ),
    ),
    {},
    main_mark=SECOND_GENERATOR,
)
SOURCES = Layout(
    "tab_sources",
    "sources",
    (
        Group(
            ARROW.format(source_title(CC3M), source_title(COCO)),
            _columns("cc3m2coco", FIVE, CC3M, COCO),
        ),
        Group(
            ARROW.format(source_title(SS1M), source_title(COCO)),
            _columns("ss1m2coco", FIVE, SS1M, COCO),
        ),
    ),
    {},
    main_mark=SECOND_GENERATOR,
    own_marks_only=True,
)


def _marked(values: list[list[float | None]], others: int, own_only: bool) -> list[list[str]]:
    """The cells of the table: marked over all rows, or, for a table whose published rows were
    trained on other data, the best of our own rows (those after the ``others`` published rows) in
    bold and the published rows plain."""
    if not own_only:
        return mark(values, 1)
    cells = [[MISSING if value is None else number(value, 1) for value in line] for line in values]
    return cells[:others] + mark(values[others:], 1, second=False)


def _headers(group: Group) -> list[str]:
    return [column.header or column.metric.header for column in group.columns]


def literature_table(ctx: BuildContext, layout: Layout) -> Built:
    """The table of ``layout``: the published rows of other methods, then our three rows."""
    columns = [column for group in layout.groups for column in group.columns]
    rows = [
        item
        for item in published_rows(table_of(ctx, "literature"), layout.table)
        if item.cite not in OWN_CITES
    ]
    indented = sorted({item.label for item in rows if item.indent})
    if indented:
        raise BadInputError(
            LITERATURE,
            f"{layout.table}: the rows {indented} are other methods trained on our baseline "
            "captioner (indent 1); the table compares our rows only with methods as published",
            repair="Remove those rows from literature.csv, or write them unindented as methods",
        )
    readings = Readings.of(table_of(ctx, "results_long"))

    def reported(item: Published) -> list[float | None]:
        return [item.value(column.setting, column.metric.published) for column in columns]

    def measured(arm: str) -> list[float | None]:
        return [
            readings.points(
                layout.name,
                refinement(arm),
                f"{source_title(column.profile)} to {column.domain} {column.metric.header}",
                profile=column.profile,
                captioner=MAIN_CAPTIONER,
                arm=arm,
                domain=column.domain,
                metric=column.metric.native,
            )
            for column in columns
        ]

    values = [reported(item) for item in rows] + [measured(arm) for arm in CORE]
    cells = _marked(values, len(rows), layout.own_marks_only)
    width = 1 + len(columns)
    body: list[str] = []
    previous = None
    for item, line in zip(rows, cells[: len(rows)], strict=True):
        if item.group != previous:
            body += [MIDRULE] if previous is not None else []
            if item.group in layout.headings:
                body.append(heading(width, layout.headings[item.group]))
            previous = item.group
        body.append(row([item.name(), *line]))
    for arm, line in zip(CORE, cells[len(rows) :], strict=True):
        label = refinement(arm) + (layout.main_mark if arm == MAIN else "")
        body.append(shaded(arm, row([label, *line])))
    lines = grouped_header("Method", [(group.title, _headers(group)) for group in layout.groups])
    text = tabular(column_spec([len(group.columns) for group in layout.groups]), lines + body)
    return written(layout.name, text)


def _needs(layout: Layout) -> tuple[Need, ...]:
    """Each profile of the layout needs the core arms, the benchmarks it is read on and the
    metrics of its columns."""
    wanted: dict[str, tuple[set[str], set[str]]] = {}
    for group in layout.groups:
        for column in group.columns:
            benchmarks, metrics = wanted.setdefault(column.profile, (set(), set()))
            benchmarks.add(column.domain.split("-")[0])
            metrics.add(column.metric.native)
    return tuple(
        Need(
            profile, MAIN_CAPTIONER, CORE, tuple(sorted(benchmarks)), metrics=tuple(sorted(metrics))
        )
        for profile, (benchmarks, metrics) in wanted.items()
    )


def tab_indomain(ctx: BuildContext) -> Built:
    return literature_table(ctx, INDOMAIN)


def tab_crossdomain(ctx: BuildContext) -> Built:
    return literature_table(ctx, CROSSDOMAIN)


def tab_sources(ctx: BuildContext) -> Built:
    return literature_table(ctx, SOURCES)


OUTPUTS = tuple(
    Output(layout.name, (f"tables/{layout.name}.tex",), _needs(layout), (), builder)
    for layout, builder in (
        (INDOMAIN, tab_indomain),
        (CROSSDOMAIN, tab_crossdomain),
        (SOURCES, tab_sources),
    )
)
