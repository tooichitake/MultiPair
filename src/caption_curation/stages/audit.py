"""Stage 07: the post-hoc audit of the refined datasets of a source; nothing here feeds curation,
routing, generation or checkpoint selection.

The audit runs once per source, after every arm of ``[audit] arms`` is trained and evaluated
(``preflight``), so that no judge session competes with a benchmark decode and one Q-Judger
session rates the pairs of all the arms. The object is an arm's *training pairs*
(``04_pairing/<arm>/pairs.npz``; stage 02 for ``sync`` and ``pcmnet``), not what a captioner
writes. An arm's panel depends on that arm, the control and the seed alone, never on which other
arms are audited (``audit.panel``):

- ``sample``: ``[audit] sample_pairs`` pairs of the arm, whole captions from the front of one
  seeded order of all captions (the same order for every arm, so arms share captions);
- ``own`` and ``other``: the pairs of ``sample`` whose picture was drawn from the caption's own
  text or for another caption (role column of the pairs);
- ``render``: ``[audit] render_pairs`` pairs whose picture is a render;
- the control (``[audit] control``, SynC's pairs from stage 02) is listed in every stratum with
  its pair of the same captions, so the alignment cost of the arm's pictures is read against SynC
  and, inside the arm, against its own pictures;
- the arms listed before an arm in ``[audit] arms`` (``AuditConfig.compared_with``; the PCM-Net
  data of ``pcmnet`` for the main arm) are compared in ``judge.json`` ``paired`` over the
  captions both panels cover. Their panels are among the rated ones, so no pair is rated for the
  comparison; the order of ``[audit] arms`` is the order of the comparison.

Per arm, in ``07_audit/<arm>/``:

- ``diversity.json``: unique and effective pictures, reuse, pictures per caption, render share and
  the word/concept divergence from the source captions, of the arm and the control, from the
  pairs alone (no model, no picture file);
- ``panel.json`` and ``judge.json``: the rated panel and the Q-Judger summary of it;
- ``human/`` and ``key/``: a shuffled CSV of the panel's distinct pairs (images renamed by item
  number, no arm, role or render marking, nothing else in the folder) and, beside it, the key file
  that maps the items back; ``audit.human.merge_human_exports`` joins the exports of several arms
  into one blind panel. A panel a rater has already filled in is never overwritten;
- ``summary.json`` and ``data_dictionary.json``.

The ratings are kept once per source in ``07_audit/judge`` (``audit_judge``). The stage's own
receipt, events and logs are in ``07_audit/``. The renders of an arm are listed by the pairing
stage in ``04_pairing/<arm>/renders.npz`` (``caption_row``, ``image_row`` in the union image index
after the pool pictures, ``image_id``, ``sha256``) and found in the arm's render bank
(``PairingRecipe.bank_directory``: the FLUX bank, or the SD1.4 redraw bank). The ``render``
stratum holds exactly the pairs whose picture is one of those rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..audit import human
from ..audit import summary as summaries
from ..audit.panel import PanelItem
from ..context import RunContext
from ..data.pairs import Pairs
from ..data.tables import CaptionTable, ImageTable
from ..metrics.concepts import TermMatrix, concept_matrix
from ..metrics.pair_diversity import diversity
from ..utils.integrity import require
from ..utils.io import write_json
from . import layout
from .audit_judge import rate_pairs
from .audit_panel import arm_panel, arm_pictures, control_of
from .dictionaries import AUDIT_DICTIONARY
from .layout import CONCEPT_CACHE, SPACY_MODEL

logger = logging.getLogger(__name__)


@dataclass
class ArmAudit:
    """What the audit of one arm keeps between the panels and the ratings: where its outputs go,
    its control, the summary written so far (diversity and human export) and the items of its
    rated panel."""

    arm: str
    directory: Path
    control: str | None
    summary: dict
    items: list[PanelItem]


def term_matrices(ctx: RunContext, texts: list[str]) -> tuple[TermMatrix, TermMatrix | None]:
    """Caption x word and caption x concept incidence of the source (the concept matrix is the
    stage-02 cache; None when the pinned dependency parser is not installed)."""
    words = TermMatrix.from_words(texts)
    model = ctx.path(SPACY_MODEL)
    if not model.is_dir():
        logger.warning("No dependency parser at %s: concept divergence is not computed", model)
        return words, None
    with ctx.operation("concept_matrix", captions=len(texts)):
        return words, concept_matrix(texts, model, ctx.path(CONCEPT_CACHE))


def preflight(ctx: RunContext) -> None:
    """The checks of a start, made before the invocation's receipt exists: the profile audits
    arms, every one of them is evaluated (so trained, with its pairs complete) and the control's
    pairs (SynC's, stage 02) are complete."""
    audit = ctx.config.audit
    require(
        bool(audit.arms),
        f"{ctx.config.path} lists no arm in [audit] arms, so it has no audit",
        repair="Run the audit with the profile of the source that lists its arms",
    )
    for arm in audit.arms:
        ctx.require("evaluation", arm)
    layout.pairs_path(ctx, audit.control)


def audit_arm(
    ctx: RunContext,
    arm: str,
    control_pairs: Pairs,
    captions: CaptionTable,
    pool: ImageTable,
    terms: dict,
) -> ArmAudit:
    """The arm's diversity block, its human export and its rated panel (``panel.json``), the
    parts of its audit that need no rating."""
    config = ctx.config.audit
    directory = ctx.output / arm
    control_method = control_of(config, arm)
    control = None if control_method is None else control_pairs
    pairs = Pairs.load(layout.pairs_path(ctx, arm))
    pictures = arm_pictures(ctx, arm, pairs, pool)
    num_images = len(pictures.paths)
    summary: dict = {"method": arm, "control": control_method}
    with ctx.operation("diversity", arm=arm, pairs=len(pairs)):
        block = {
            "method": arm,
            "arm": diversity(pairs, num_images=num_images, **terms).to_record(),
            "control_method": control_method,
            "control": (
                None
                if control is None
                else diversity(control, num_images=num_images, **terms).to_record()
            ),
        }
        write_json(directory / "diversity.json", block)
        summary["diversity"] = block

    def panel(sample_pairs: int, render_pairs: int) -> tuple[dict, list[PanelItem]]:
        return arm_panel(
            ctx,
            arm,
            pairs,
            control,
            captions,
            pictures,
            sample_pairs=sample_pairs,
            render_pairs=render_pairs,
        )

    # the human export is a prefix of the rated panel: ratings and human scores share pairs
    _, items = panel(config.human_sample_pairs, config.human_render_pairs)
    summary["human"] = human.human_export(directory / "human", items, config.seed + 2, ctx.path)
    strata, items = panel(config.sample_pairs, config.render_pairs)
    write_json(
        directory / "panel.json",
        {
            stratum: {
                "methods": [arm, *([control_method] if len(selection.control_positions) else [])],
                "caption_rows": selection.caption_rows.tolist(),
                "arm_pairs": len(selection.arm_positions),
                "control_pairs": len(selection.control_positions),
            }
            for stratum, selection in strata.items()
        },
    )
    return ArmAudit(arm, directory, control_method, summary, items)


def summarize_arm(
    ctx: RunContext, audited: ArmAudit, records: dict, compared: list[PanelItem]
) -> None:
    """The arm's ``judge.json`` from the stored ratings, then its ``summary.json`` and data
    dictionary; ``compared`` are the items of the panels of the arms it is compared with."""
    config = ctx.config.audit
    judge = summaries.judge_summary(
        audited.items,
        records,
        options=config.judge_options,
        seed=config.seed,
        arm=audited.arm,
        control=audited.control,
        compared=compared,
    )
    write_json(audited.directory / "judge.json", judge)
    audited.summary["judge"] = judge
    write_json(audited.directory / "data_dictionary.json", AUDIT_DICTIONARY)
    write_json(audited.directory / "summary.json", audited.summary)


def run(ctx: RunContext) -> dict[str, dict]:
    """The audit of ``[audit] arms``: every arm's diversity block, human export and panel, one
    Q-Judger session over the pairs of all the panels, then every arm's summary. Returns the
    summary of each arm by its id."""
    from ..utils.event_log import quiet_third_party

    quiet_third_party()
    config = ctx.config.audit
    prepare = layout.prepare_dir(ctx)
    captions = CaptionTable.load(prepare / layout.TABLES)
    pool = ImageTable.load(prepare / layout.TABLES)
    control_pairs = Pairs.load(layout.pairs_path(ctx, config.control))
    words, concepts = term_matrices(ctx, captions.texts)
    terms = {"num_captions": len(captions), "words": words, "concepts": concepts}
    audited = {
        arm: audit_arm(ctx, arm, control_pairs, captions, pool, terms) for arm in config.arms
    }
    with ctx.operation("judge_panels", items=sum(len(a.items) for a in audited.values())):
        records = rate_pairs(ctx, (item for a in audited.values() for item in a.items))
    for arm, entry in audited.items():
        compared = [
            item
            for other in config.compared_with(arm)
            for item in audited[other].items
            if item.method == other
        ]
        summarize_arm(ctx, entry, records, compared)
    return {arm: entry.summary for arm, entry in audited.items()}
