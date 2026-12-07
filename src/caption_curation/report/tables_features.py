"""The statistics the gain predictor reads: the groups of the render-free features of a caption
(``selection.features.group_names`` of the source's resolved selection settings) with the number
of statistics of each group and what the group describes.

The groups and their counts are the code's (the resolved profile of the first source); the
sum is checked against the number of columns stage 03 recorded for the fit, so a table that
names other statistics than the fitted ones is an error.
"""

from __future__ import annotations

from ..context import load_project_config
from ..selection.features import group_names
from ..selection.typicality import SPACES
from .errors import BadInputError
from .latex import row
from .outputs import BuildContext, Built, Output
from .paper_layout import COCO, MAIN, MAIN_CAPTIONER
from .study import Need
from .table_kit import MIDRULE, number, pick, table_of, tabular, written

# (the paper's name of the group, what its statistics describe), by the code's group name.
TYPICALITY = "nearest $k$-means center, cosine to the mean, cluster size, and principal components"
GROUPS = {
    "sd_candidates": (
        "Candidates",
        "alignment scores and SigLIP2 similarities of its candidates in the original pool",
    ),
    "own_pictures": (
        "Original image",
        "rank, alignment score, and SigLIP2 similarity of the caption's original image",
    ),
    "sd_flow": (
        "Original-pool assignment",
        (
            "how the flow (3) on the original pool, with all candidates admissible, treats the "
            "caption and its original image"
        ),
    ),
    "hubness": (
        "Hubness",
        "how often the caption and its original image are retrieved, also by poor matches",
    ),
    "neighbourhood": (
        "Neighborhood",
        "alignment scores of the captions whose images it retrieves",
    ),
    "text": (
        "Text",
        "length, word frequencies of the source, rare words, and duplicates",
    ),
    "typicality_sbert": ("Typicality, MiniLM", f"{TYPICALITY} of the MiniLM sentence embedding"),
    "typicality_sigtext": (
        "Typicality, SigLIP2 text",
        f"{TYPICALITY} of the SigLIP2 text embedding",
    ),
    "typicality_sigimg": (
        "Typicality, SigLIP2 image",
        f"{TYPICALITY} of the SigLIP2 embedding of the original image",
    ),
}
assert {f"typicality_{space}" for space in SPACES} <= set(GROUPS)
SPEC = r"l c >{\raggedright\arraybackslash}p{4.1cm}"  # the description wraps, ragged right


def tab_s_features(ctx: BuildContext) -> Built:
    """One row per group of the features of the first source's gain predictor: its name, the
    number of statistics and what they describe; the last row is the total."""
    entry = ctx.study.profile(COCO).entry(MAIN_CAPTIONER)
    groups = group_names(load_project_config(entry.profile, ctx.study.root).selection)
    unnamed = sorted(set(groups) - set(GROUPS))
    if unnamed:
        raise BadInputError(
            "selection.features",
            f"the feature groups {unnamed} have no name and description in the report",
            repair="Describe the group in report/tables_features.py (GROUPS)",
        )
    fitted = pick(
        "tab_s_features",
        table_of(ctx, "selection"),
        "Total",
        "Statistics",
        profile=COCO,
        arm=MAIN,
        group="all",
    )["features"]
    total = sum(len(names) for names in groups.values())
    if fitted != total:
        raise BadInputError(
            "03_selection/summary.json",
            f"stage 03 fitted {fitted} features, the code's groups name {total}",
            repair="Run stage 03 again with the code of the report",
        )
    lines = [row(["Group", "Statistics", "Description"]), MIDRULE]
    for name, names in groups.items():
        label, description = GROUPS[name]
        lines.append(row([label, number(len(names), 0), description]))
    lines += [MIDRULE, row(["Total", number(total, 0), ""])]
    return written("tab_s_features", tabular(SPEC, lines))


OUTPUTS = (
    Output(
        "tab_s_features",
        ("tables/tab_s_features.tex",),
        (Need(COCO, MAIN_CAPTIONER, (MAIN,)),),
        (),
        tab_s_features,
    ),
)
