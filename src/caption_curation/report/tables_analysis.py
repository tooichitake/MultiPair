"""The table of the supplement's analysis of the orderings of the captions for the re-rendering
budget. Every number is a field of ``orderings`` or ``selection``."""

from __future__ import annotations

from collections.abc import Sequence

from ..selection.analysis import ORDERINGS
from .latex import MISSING, row
from .numbers import Format
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, FULL, MAIN, MAIN_CAPTIONER
from .study import Need
from .table_arms import title
from .table_kit import MIDRULE, number, pick, shaded, table_of, tabular, written

PERCENT = Format(1, scale=100)  # a share printed in percent (one decimal), without the sign
LENGTH_LABELS = ("short", "medium", "long")  # the reference-length terciles, shortest first
# The orderings the table lists, in the order of the paper's table, with the row label (the
# ordering's own name is the registry's, ``selection.analysis.ORDERINGS``). ``repair`` is the main
# arm's own set: the priority groups in the order of the rank sum (its row is shaded).
# ``random_draws`` is the curve of the figure, not a row.
ROW_LABELS = {
    "random_arm": "Random",
    "longest": "Longest captions",
    "priority_groups_random": "Priority groups, random order",
    MAIN: "Priority groups, rank-sum order",
    "lowest_sd_fit": "Lowest alignment score",
    "rank_sum": "Rank sum",
    "predicted": "Predicted gain",
    "oracle": "Oracle",
}
assert set(ROW_LABELS) | {"random_draws"} == set(ORDERINGS)


# ---- tab_s_selection: the orderings for the re-rendering budget --------------------------------


def tab_s_selection(ctx: BuildContext) -> Built:
    """The gain a set of the registered budget captures, the share of its captions that gain and
    the rank correlation of its ordering with the gain outside the pilot, for each
    ordering of the captions (the analysis of the arm that renders every caption)."""
    orderings = [
        item
        for item in table_of(ctx, "orderings")
        if item["profile"] == COCO and item["arm"] == FULL
    ]
    share = pick(
        "tab_s_selection",
        table_of(ctx, "selection"),
        title(MAIN),
        "budget",
        profile=COCO,
        arm=MAIN,
        group="all",
    )["recipe_share"]
    budget = Format(0, percent=True).printed(share)
    header = (
        rf"Selection of {budget} & \shortstack{{Captured\\gain (\%)}} & "
        r"\shortstack{Gain\\$>0$ (\%)} & Spearman \\"
    )
    lines = [header, MIDRULE]
    for name, label in ROW_LABELS.items():
        found = pick("tab_s_selection", orderings, label, "ordering", ordering=name)
        # undefined values are empty (a total gain that is not positive, a constant score)
        captured, spearman = found.get("captured_pct"), found.get("spearman_out_of_pilot")
        cells = [
            MISSING if captured is None else number(captured, 1),
            PERCENT.printed(found["share_positive"]),
            MISSING if spearman is None else number(spearman, 2),
        ]
        lines.append(shaded(name, row([label, *cells])))
    return written("tab_s_selection", tabular("l ccc", lines))


def _need(*arms: str, benchmarks: Sequence[str], extended: bool = False) -> tuple[Need, ...]:
    return (Need(COCO, MAIN_CAPTIONER, tuple(arms), tuple(benchmarks), extended=extended),)


OUTPUTS = (
    Output(
        "tab_s_selection",
        ("tables/tab_s_selection.tex",),
        _need(MAIN, FULL, benchmarks=()),
        (),
        tab_s_selection,
    ),
)
