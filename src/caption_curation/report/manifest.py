"""The outputs of the report, in the order they are built, with what each requires.

An output is a name, the files it writes, what it needs of the study (``Need``: a captioner of a
source with arms, benchmarks, metrics and extended metrics) and its builder. The tidy tables come
first, then the tables of the paper (``tables_*.OUTPUTS``, one output per ``tables/<name>.tex``),
which only format the tidy tables, then the picks of the example figures and their pictures
(``figures_pictures.PICTURE_OUTPUTS``), then the numbers of the text. A formal report builds every
output and stops when the study lacks what one needs (``MissingArmError``); a smoke report builds
the outputs whose needs are met and lists the others in ``manifest.json`` (``not_built``). This is
the one place where the report chooses whether to build something.
"""

from __future__ import annotations

from . import (
    figures_analysis,
    figures_gain,
    figures_pictures,
    numbers_build,
    tables_analysis,
    tables_content,
    tables_data,
    tables_features,
    tables_hyperparameters,
    tables_literature,
    tables_related,
    tables_reproduction,
    tables_results,
    tables_sources,
    tables_variants,
    tidy_audit,
    tidy_config,
    tidy_cost,
    tidy_data,
    tidy_flows,
    tidy_photos,
    tidy_render_use,
    tidy_results,
    tidy_selection,
    tidy_spice,
    tidy_text,
    tidy_views,
)
from .inputs import examples, history, literature
from .outputs import BuildContext, Built, Output
from .paper_layout import (
    COCO,
    FULL,
    MAIN,
    MAIN_CAPTIONER,
    ONE_IMAGE,
    PAPER_SOURCES,
    REDRAW,
    RELATED_ONE,
    RELATED_TWO,
    SECOND_CAPTIONER,
    SYNC,
)
from .study import Need


def _need(*arms: str, extended: bool = False, audited: tuple[str, ...] = ()) -> tuple[Need, ...]:
    return (Need(COCO, MAIN_CAPTIONER, arms, extended=extended, audited=audited),)


def _read_inputs(ctx: BuildContext) -> Built:
    """Read and check the inputs folder, the one place that opens it: the published and the
    earlier numbers become the tables ``literature`` and ``history`` that the tables of the paper
    and the macros read (kept in memory, not written), and the picks of the example figures (drawn
    by a later package) are validated."""
    examples(ctx.records)
    return Built(memory={"literature": literature(ctx.records), "history": history(ctx.records)})


ARM_READING = ("evaluation_summary",)
ANALYSIS = ("selection_analysis", "pairing_identity", "pairing_summary")
OUTPUTS = (
    Output("inputs", (), (), (), _read_inputs),
    Output(
        "results_long",
        ("results_long.csv",),
        _need(SYNC),
        (*ARM_READING, "readings"),
        tidy_results.results_long,
    ),
    Output(
        "windows_long",
        ("windows_long.csv",),
        _need(SYNC),
        (*ARM_READING, "windows", "training_summary"),
        tidy_results.windows_long,
    ),
    Output(
        "checkpoint_choice",
        ("checkpoint_choice.csv",),
        _need(SYNC),
        (*ARM_READING, "chosen_windows"),
        tidy_results.checkpoint_choice,
    ),
    Output(
        "diversity",
        ("diversity.csv",),
        _need(SYNC, extended=True),
        ("extended",),
        tidy_text.diversity,
    ),
    Output(
        "objects", ("objects.csv",), _need(SYNC, extended=True), ("extended",), tidy_text.objects
    ),
    Output(
        "image_groups",
        ("image_groups.csv",),
        _need(SYNC, MAIN),
        ("corpus", "per_image", "extended_per_image", "benchmark_images"),
        tidy_text.image_groups,
    ),
    Output(
        "spice_parts",
        ("spice_parts.csv",),
        (
            *(
                Need(source, MAIN_CAPTIONER, (SYNC,), metrics=("SPICE",))
                for source in PAPER_SOURCES
            ),
            Need(COCO, SECOND_CAPTIONER, (SYNC,), metrics=("SPICE",)),
        ),
        ("per_image",),
        tidy_spice.spice_parts,
    ),
    Output(
        "benchmarks", ("benchmarks.csv",), _need(SYNC), ("prepare_summary",), tidy_data.benchmarks
    ),
    Output(
        "pairs",
        ("pairs.csv",),
        _need(SYNC),
        (
            "baseline_metrics",
            "baseline_pairs",
            "baseline_exposure",
            "pairing_summary",
            "pairing_identity",
            "pairing_pairs",
            "pairing_exposure",
            "job",
        ),
        tidy_data.pairs,
    ),
    Output(
        "image_use",
        ("image_use.csv",),
        _need(SYNC),
        ("baseline_arrays", "pairing_arrays"),
        tidy_data.image_use,
    ),
    Output(
        "exposure",
        ("exposure.csv",),
        _need(SYNC),
        ("baseline_exposure", "pairing_exposure"),
        tidy_data.exposure,
    ),
    Output(
        "view_similarity",
        ("view_similarity.csv",),
        (
            *(Need(source, MAIN_CAPTIONER, (MAIN,)) for source in PAPER_SOURCES),
            Need(COCO, MAIN_CAPTIONER, (REDRAW,)),
        ),
        ("pairing_pairs", "pairing_renders", "pool_features", "arm_features"),
        tidy_views.view_similarity,
    ),
    Output(
        "same_photo",
        ("same_photo.csv",),
        tuple(
            Need(source, MAIN_CAPTIONER, (MAIN,))
            for source in PAPER_SOURCES
            if tidy_photos.written_for_photographs(source)
        ),
        ("benchmark_metadata", "captions", "pairing_pairs", "pairing_renders", "pool_features"),
        tidy_photos.same_photo,
    ),
    Output(
        "related_flows",
        ("related_flows.csv",),
        _need(MAIN, RELATED_ONE, RELATED_TWO),
        ("pairing_pairs",),
        tidy_flows.related_flows,
    ),
    Output(
        "render_use",
        ("render_use.csv",),
        tuple(Need(source, MAIN_CAPTIONER, (MAIN,)) for source in PAPER_SOURCES),
        (
            "captions",
            "pairing_summary",
            "pairing_renders",
            "pairing_pairs",
            "baseline_pairs",
        ),
        tidy_render_use.render_use,
    ),
    Output(
        "selection",
        ("selection.csv",),
        _need(MAIN),
        ("selection_summary", *ANALYSIS),
        tidy_selection.selection,
    ),
    Output(
        "orderings",
        ("orderings.csv",),
        _need(MAIN, FULL),
        ANALYSIS,
        tidy_selection.orderings,
    ),
    Output(
        "gain_hist",
        ("gain_hist.csv", "gain_means.csv"),
        _need(MAIN, FULL),
        ("gain_hist", "pairing_summary"),
        tidy_selection.gain_hist,
    ),
    Output(
        "audit",
        ("audit.csv",),
        _need(MAIN, audited=(MAIN,)),
        ("judge",),
        tidy_audit.audit,
    ),
    Output(
        "audit_paired",
        ("audit_paired.csv",),
        _need(MAIN, audited=(MAIN,)),
        ("judge",),
        tidy_audit.audit_paired,
    ),
    Output(
        "judge_controls",
        ("judge_controls.csv",),
        _need(MAIN, ONE_IMAGE, audited=(MAIN,)),
        (
            "audit_panel",
            "judge_records",
            "images",
            "pairing_pairs",
            "pairing_renders",
            "pairing_summary",
        ),
        tidy_audit.judge_controls,
    ),
    Output(
        "cost",
        ("cost.csv",),
        _need(SYNC),
        ("receipt:*", "invocations:*", "pilot_renders", "front_end", "pairing_summary", "job"),
        tidy_cost.cost,
    ),
    Output(
        "hyperparameters",
        ("hyperparameters.csv",),
        _need(MAIN),
        ("training_summary", "pairing_summary"),
        tidy_config.hyperparameters,
    ),
    *tables_literature.OUTPUTS,
    *tables_data.OUTPUTS,
    *tables_features.OUTPUTS,
    *tables_results.OUTPUTS,
    *tables_variants.OUTPUTS,
    *tables_analysis.OUTPUTS,
    *tables_reproduction.OUTPUTS,
    *tables_sources.OUTPUTS,
    *tables_related.OUTPUTS,
    *tables_content.OUTPUTS,
    *tables_hyperparameters.OUTPUTS,
    *figures_analysis.OUTPUTS,
    *figures_gain.OUTPUTS,
    *figures_pictures.PICTURE_OUTPUTS,
    Output(
        "numbers",
        ("numbers.csv", "macros.tex"),
        (),
        (),
        numbers_build.build_numbers,
    ),
)
OUTPUT_NAMES = tuple(output.name for output in OUTPUTS)
