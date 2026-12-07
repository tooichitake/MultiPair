"""The reproduction table: the published CIDEr of the baseline captioner and of SynC next to our
reproductions of both.

The reported numbers are rows of ``literature.csv`` (the baseline of the PCM-Net paper and SynC as
a plug-in on PCM-Net, and the second captioner with SynC on it), ours are readings of the baseline
arm and of SynC's arm under the protocol of the paper, so the table holds no number of an earlier
revision. The settings are the four that SynC reports with PCM-Net and the two it reports with the
second captioner (COCO and NoCaps); every cell has one decimal.
"""

from __future__ import annotations

from ..registry import method_title
from .errors import MissingCellError
from .latex import MISSING, escape, heading, row
from .outputs import BuildContext, Built, Output
from .paper_layout import MAIN_CAPTIONER, PCMNET, SECOND_CAPTIONER, SYNC
from .study import Need
from .table_arms import captioner_title, title
from .table_kit import (
    ARROW,
    CIDER,
    MIDRULE,
    Readings,
    number,
    published_rows,
    source_title,
    table_of,
    tabular,
    written,
)

# (source, test, literature table, literature setting): the settings of the paper that SynC
# reports with PCM-Net.
SETTINGS = (
    ("coco", "coco", "indomain", "coco"),
    ("coco", "flickr30k", "crossdomain", "coco2flickr"),
    ("flickr30k", "flickr30k", "indomain", "flickr30k"),
    ("flickr30k", "coco", "crossdomain", "flickr2coco"),
)


# The settings of the second captioner (source, test, literature table, setting): the table of its
# published rows is named by the captioner.
SECOND_SETTINGS = (
    ("coco", "coco", SECOND_CAPTIONER, "coco"),
    ("coco", "nocaps", SECOND_CAPTIONER, "nocaps_all"),
)
CAPTIONER_SETTINGS = ((MAIN_CAPTIONER, SETTINGS), (SECOND_CAPTIONER, SECOND_SETTINGS))


def _reported(ctx: BuildContext, table: str, setting: str, label: str, *, plug_in: bool) -> str:
    """The published CIDEr of the method ``label`` (a plug-in row of PCM-Net, or the baseline row)
    in a setting of ``table``; ``--`` if the paper reports none."""
    rows = [
        item
        for item in published_rows(table_of(ctx, "literature"), table)
        if item.label == label and bool(item.indent) == plug_in
    ]
    if len(rows) != 1:
        raise MissingCellError(
            "tab_reproduction", label, setting, where=f"{len(rows)} published rows"
        )
    value = rows[0].value(setting, CIDER.published)
    return MISSING if value is None else number(value, 1)


def _ours(
    readings: Readings, arm: str, setting: str, profile: str, domain: str, captioner: str
) -> str:
    """The CIDEr of one of our arms in a setting, one decimal."""
    points = readings.points(
        "tab_reproduction",
        title(arm),
        setting,
        profile=profile,
        captioner=captioner,
        arm=arm,
        domain=domain,
        metric=CIDER.native,
    )
    return number(points, 1)


# The four number columns are two pairs (reported, ours); the gap between the pairs is the wider.
SPEC = r"l@{\hspace{8pt}}c@{\hspace{8pt}}c@{\hspace{14pt}}c@{\hspace{8pt}}c"


def tab_reproduction(ctx: BuildContext) -> Built:
    """Per captioner a block of settings: the published CIDEr of the baseline and of SynC beside
    our reproductions of both."""
    readings = Readings.of(table_of(ctx, "results_long"))
    control = method_title(SYNC)  # the published row of SynC as a plug-in on it
    groups = rf" & \multicolumn{{2}}{{c}}{{Baseline}} & \multicolumn{{2}}{{c}}{{{title(SYNC)}}} \\"
    columns = r"Setting & Reported & Reproduced & Reported & Reproduced \\"
    lines = [groups, r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", columns, MIDRULE]
    for position, (captioner, settings) in enumerate(CAPTIONER_SETTINGS):
        baseline = captioner_title(captioner)  # the published row of the baseline captioner
        lines += [MIDRULE] if position else []
        lines.append(heading(5, escape(baseline)))
        for profile, domain, table, setting in settings:
            name = ARROW.format(source_title(profile), source_title(domain))
            cells = [
                name,
                _reported(ctx, table, setting, baseline, plug_in=False),
                _ours(readings, PCMNET, name, profile, domain, captioner),
                _reported(ctx, table, setting, control, plug_in=True),
                _ours(readings, SYNC, name, profile, domain, captioner),
            ]
            lines.append(row(cells))
    return written("tab_reproduction", tabular(SPEC, lines))


OUTPUTS = (
    Output(
        "tab_reproduction",
        ("tables/tab_reproduction.tex",),
        tuple(
            Need(profile, captioner, (PCMNET, SYNC), (domain,), metrics=(CIDER.native,))
            for captioner, settings in (
                (MAIN_CAPTIONER, SETTINGS),
                (SECOND_CAPTIONER, SECOND_SETTINGS),
            )
            for profile, domain, *_ in settings
        ),
        (),
        tab_reproduction,
    ),
)
