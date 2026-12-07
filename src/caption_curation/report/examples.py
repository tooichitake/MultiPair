"""The ``examples`` output: the picks of the example figures as one table.

``examples.json`` registers what each figure shows (a caption row, image ids with reasons, or a
rule: a seed, a count and the pool to draw from); this output draws the picks, finds the
pictures, texts and numbers in the records and writes ``examples.csv``
(columns in ``examples_table``). The figures (``figures_pictures``) and the macros of the teaser
read the table, not the records, so the picks are data of the report in their own right.

Pools: the images of the test split for the caption figures (named, or drawn), the
captions that have a related picture in the main arm's pairs for the training-pairs figure, the
arm's render set for the re-rendered figure. A figure shows the draw in the order drawn (the
training-pairs figure in the order of the caption rows). The training pairs of the supplement are
drawn the same way in each caption source the rule names (``source_pair_rows``); their rows are
the table ``examples_sources``, which the figure of the four sources writes, so that the figures of
the COCO study do not need the other sources.
"""

from __future__ import annotations

import numpy as np

from .errors import BadInputError
from .examples_marks import marked_spans
from .examples_rules import (
    CAPTIONS,
    RERENDERED,
    SELECTED,
    TRAINING_PAIRS,
    TRAINING_PAIRS_SOURCES,
    CaptionPick,
    Named,
    PairPick,
    picks,
)
from .examples_table import PICTURE, draw, gain_at, make_row, picture_columns
from .examples_teaser import teaser_rows
from .inputs import EXAMPLES
from .inputs import examples as read_examples
from .outputs import BuildContext, Built, Row
from .paper_layout import COCO, FULL, MAIN, MAIN_CAPTIONER, PAPER_SOURCES, SYNC
from .pictures import Pictures
from .study import Need

OWN_PAIR, RELATED_PAIR = 1, 2  # the ``role`` of a caption's own and of a related picture
NEEDS = (
    Need(
        COCO,
        MAIN_CAPTIONER,
        (SYNC, MAIN, FULL),
        benchmarks=(COCO,),
        extended=True,
    ),
)
READS = (
    "benchmark_images",
    "benchmark_references",
    "captions",
    "images",
    "baseline_pairs",
    "pairing_summary",
    "pairing_pairs",
    "pairing_renders",
    "render_gain",
    "window",
    "predictions",
    "extended_lists",
    "corpus",
    "per_image",
)


def _arms_of(ctx: BuildContext) -> tuple[str, ...]:
    return ctx.study.profile(COCO).entry(MAIN_CAPTIONER).arms


def _cider_differences(
    ctx: BuildContext, name: str, benchmark: str, ids: list[str], named: Named
) -> list[str]:
    """Per named image, the per-image CIDEr (x100) of the main arm minus SynC's at the chosen
    window of every seed of the COCO study, in seed order, ``;``-joined at one decimal; each must
    meet the registered margin (a win at least ``cider_margin`` above, a failure as far below)."""
    profile = ctx.study.profile(COCO)
    entry = profile.entry(MAIN_CAPTIONER)
    differences = np.zeros((len(ids), len(entry.seeds)))
    for column, seed in enumerate(entry.seeds):
        scores = {}
        for arm in (MAIN, SYNC):
            fields = {"captioner": MAIN_CAPTIONER, "arm": arm, "seed": seed, "domain": benchmark}
            order = ctx.records.get(profile, "corpus", **fields)["image_ids"]
            values = ctx.records.get(profile, "per_image", **fields)["CIDEr"]
            scores[arm] = dict(zip(order, values, strict=True))
        differences[:, column] = [100 * (scores[MAIN][i] - scores[SYNC][i]) for i in ids]
    margin = named.cider_margin
    for example, image_id in enumerate(ids):
        sign = -1.0 if named.failures[example] else 1.0
        if (sign * differences[example] < margin).any():
            raise BadInputError(
                EXAMPLES,
                f"{name}: {image_id} is a {named.outcome(example)} by a CIDEr margin of {margin}, "
                f"but the main arm minus SynC is {differences[example].round(1).tolist()} over "
                f"the seeds {list(entry.seeds)}",
                repair="Name test images that meet the registered rule, or state the margin "
                "they meet",
            )
    return [";".join(f"{value:.1f}" for value in row) for row in differences]


def caption_rows(
    ctx: BuildContext,
    pictures: Pictures,
    name: str,
    pick: CaptionPick,
) -> list[Row]:
    """Test images drawn by the rule or named by the registered ids (``pick.images``),
    each with its reference (the first, or the first that names the example's word) and the
    caption of every arm at the chosen window of the fit of seed ``fit_seed``; the unsupported
    words are the CHAIR record's."""
    records, profile = ctx.records, pictures.profile
    missing = [arm for arm in pick.arms if arm not in _arms_of(ctx)]
    if missing:
        raise BadInputError(
            EXAMPLES,
            f"{name}: the arms {missing} are not trained in {COCO}",
            repair=f"Name arms the {COCO} profile trains ({list(_arms_of(ctx))})",
        )
    images = records.get(profile, "benchmark_images", dataset=pick.benchmark, split=pick.split)
    references = records.get(
        profile, "benchmark_references", dataset=pick.benchmark, split=pick.split
    )
    chosen = pick.images.indices(images, name)
    ids = [images[index]["image_id"] for index in chosen]
    found = pictures.test(pick.benchmark, pick.split, ids)
    captions = {
        arm: records.predictions(profile, MAIN_CAPTIONER, arm, pick.fit_seed, pick.benchmark)
        for arm in pick.arms
    }
    lists = {
        arm: {
            record["image_id"]: record
            for record in records.get(
                profile,
                "extended_lists",
                captioner=MAIN_CAPTIONER,
                arm=arm,
                seed=pick.fit_seed,
                domain=pick.benchmark,
            )
        }
        for arm in pick.arms
    }
    margins = [{} for _ in ids]  # the CIDEr margin columns of each image row
    if isinstance(pick.images, Named) and pick.images.cider_margin is not None:
        if not {MAIN, SYNC} <= set(pick.arms):
            raise BadInputError(
                EXAMPLES,
                f"{name}: a CIDEr margin compares {MAIN} with {SYNC}; the arms are {pick.arms}",
                repair=f"Name the arms {SYNC} and {MAIN}, or drop the margin",
            )
        differences = _cider_differences(ctx, name, pick.benchmark, ids, pick.images)
        margins = [
            {"cider_margin": pick.images.cider_margin, "cider_differences": text}
            for text in differences
        ]
    rows: list[Row] = []
    for example, (index, image_id) in enumerate(zip(chosen, ids, strict=True)):
        shared = {"image_id": image_id, "test_index": index}
        rows.append(
            make_row(
                name,
                example,
                "image",
                PICTURE,
                relation="test",
                outcome=pick.images.outcome(example),
                fit_seed=pick.fit_seed,
                **shared,
                **margins[example],
                **picture_columns(found[image_id]),
            )
        )
        rows.append(
            make_row(
                name,
                example,
                "reference",
                "reference",
                text=pick.images.reference(example, references[image_id]),
                **shared,
            )
        )
        for arm in pick.arms:
            text = captions[arm][image_id]
            spans: list[tuple[int, int]] = []
            if pick.marks:
                record = lists[arm][image_id]
                spans = marked_spans(
                    text,
                    record["chair__hallucinated"],
                    record["chair__mentioned"],
                    where=f"{name}: {arm}, {image_id}",
                )
            rows.append(
                make_row(
                    name,
                    example,
                    arm,
                    "prediction",
                    text=text,
                    arm=arm,
                    fit_seed=pick.fit_seed,
                    marked_words=";".join(text[start:end] for start, end in spans) or None,
                    marked_spans=";".join(f"{start}-{end}" for start, end in spans) or None,
                    **shared,
                )
            )
    return rows


def training_pair_rows(
    ctx: BuildContext,
    pictures: Pictures,
    pick: PairPick,
    *,
    figure: str = TRAINING_PAIRS,
    first: int = 0,
) -> list[Row]:
    """Captions that have an own and a related picture in the arm's pairs of the profile of
    ``pictures``, each with every picture the arm pairs it with (own pictures first, then the
    pictures of other captions, by rank); the examples are numbered from ``first``."""
    records, profile = ctx.records, pictures.profile
    pairs = records.get(profile, "pairing_pairs", arm=pick.arm)
    if "role" not in pairs:
        raise BadInputError(
            f"04_pairing/{pick.arm}/pairs.npz",
            "has no role column, so no caption has a related picture",
            repair="Draw the pairs figure from an arm of the own-plus construction",
        )
    with_own = pairs["caption_row"][pairs["role"] == OWN_PAIR]
    with_related = pairs["caption_row"][pairs["role"] == RELATED_PAIR]
    pool = np.intersect1d(with_own, with_related)  # sorted, unique
    chosen = sorted(draw(pool, pick.seed, pick.count, what=f"{figure} in {profile.source}"))
    arm = pictures.arm(pick.arm)
    texts = records.rows(profile, "captions", chosen)
    rows: list[Row] = []
    for example, caption_row in enumerate(chosen, start=first):
        found = np.flatnonzero(pairs["caption_row"] == caption_row)
        order = found[np.lexsort((pairs["rank"][found], pairs["role"][found]))]
        image_rows = [int(pairs["image_row"][i]) for i in order]
        shown = arm.of_image_rows(image_rows)
        rows.append(
            make_row(
                figure,
                example,
                "caption",
                "caption",
                source=profile.source,
                caption_row=caption_row,
                text=texts[caption_row]["text"],
            )
        )
        for number, (index, image_row) in enumerate(zip(order, image_rows, strict=True), start=1):
            own = int(pairs["role"][index]) == OWN_PAIR
            rows.append(
                make_row(
                    figure,
                    example,
                    f"picture{number}",
                    PICTURE,
                    source=profile.source,
                    caption_row=caption_row,
                    relation="own" if own else "related",
                    paired=1,
                    rank=int(pairs["rank"][index]),
                    image_row=image_row,
                    **picture_columns(shown[image_row]),
                )
            )
    return rows


def source_pair_rows(ctx: BuildContext) -> list[Row]:
    """The training pairs of the supplement: the rule of ``TRAINING_PAIRS_SOURCES`` drawn in each
    caption source it names, in its order, the examples numbered on across the sources."""
    document = read_examples(ctx.records)
    name = str(ctx.records.input_file(EXAMPLES, what="the examples of the qualitative figures"))
    pick = picks(document, name).training_pairs_sources
    unknown = [source for source in pick.sources if source not in PAPER_SOURCES]
    if unknown:
        raise BadInputError(
            EXAMPLES,
            f"{TRAINING_PAIRS_SOURCES}: {unknown} are no caption sources of the paper",
            repair=f"Name sources of {list(PAPER_SOURCES)}",
        )
    rows: list[Row] = []
    for source in pick.sources:
        pictures = Pictures(ctx.records, ctx.study.profile(source))
        rows += training_pair_rows(
            ctx,
            pictures,
            pick,
            figure=TRAINING_PAIRS_SOURCES,
            first=len({row["example"] for row in rows}),
        )
    return rows


def rerendered_rows(ctx: BuildContext, pictures: Pictures, pick: PairPick) -> list[Row]:
    """Captions of the arm's render set, each with its pool picture and its render and the SigLIP2
    cosine of both to the caption (``render_gain.npz`` of the arm that renders every caption)."""
    records, profile = ctx.records, pictures.profile
    arm = pictures.arm(pick.arm)
    positions = draw(np.arange(len(arm.render_rows)), pick.seed, pick.count, what=RERENDERED)
    chosen = [int(arm.render_rows[position]) for position in positions]
    gain = records.get(profile, "render_gain", arm=FULL)
    texts = records.rows(profile, "captions", chosen)
    sd, renders = pictures.pool(chosen), arm.renders(chosen)
    rows: list[Row] = []
    for example, caption_row in enumerate(chosen):
        fit_sd, fit_render = gain_at(gain, caption_row, FULL)
        rows.append(
            make_row(
                RERENDERED,
                example,
                "caption",
                "caption",
                caption_row=caption_row,
                text=texts[caption_row]["text"],
            )
        )
        for slot, picture, value, image_row in (
            ("sd", sd[caption_row], fit_sd, caption_row),
            ("render", renders[caption_row], fit_render, arm.pool_size + positions[example]),
        ):
            rows.append(
                make_row(
                    RERENDERED,
                    example,
                    slot,
                    PICTURE,
                    caption_row=caption_row,
                    image_row=image_row,
                    siglip2=value,
                    **picture_columns(picture),
                )
            )
    return rows


def build_examples(ctx: BuildContext) -> Built:
    """Draw the registered picks and write ``examples.csv``."""
    document = read_examples(ctx.records)
    name = str(ctx.records.input_file(EXAMPLES, what="the examples of the qualitative figures"))
    registered = picks(document, name)
    pictures = Pictures(ctx.records, ctx.study.profile(COCO))
    rows = teaser_rows(ctx, pictures, registered.teaser)
    rows += caption_rows(ctx, pictures, CAPTIONS, registered.captions)
    rows += caption_rows(ctx, pictures, SELECTED, registered.selected)
    rows += training_pair_rows(ctx, pictures, registered.training_pairs)
    rows += rerendered_rows(ctx, pictures, registered.rerendered)
    return Built(tables={"examples": rows})
