"""The model snapshots the pipeline pins: one list for the preparation tool and the prepare stage.

``tools/prepare_resources.py`` downloads them (``name`` is its key); stage 01 checks which are on
disk and which this profile needs. The repositories and revisions are the configuration defaults
(``config.ModelsConfig``, ``RenderConfig``, ``GenerationExecutionConfig``, ``[sd_pool]``,
``[viecap]``) and the judge's contract (``audit.judges.QJUDGER``).
"""

from __future__ import annotations

from collections.abc import Collection

from .audit.judges import QJUDGER
from .config import SD_14, Config


def pinned_models(
    config: Config,
    stages: Collection[str] = (),
    renderers: Collection[str] = (),
    *,
    every_model: bool = False,
) -> list[dict]:
    """The model snapshots the pipeline loads, each with the stages that load it and whether this
    profile's methods need it (``needed``). Nothing is required by stage 01 except the SD1.4
    generator of a generated pool; a snapshot another stage needs is only reported. ``renderers``
    are those of the profile's pairing arms: the SD1.4 generator is also listed for the redraw.
    ``every_model`` lists the SD1.4 generator and the transformer file also when this profile has
    no use for them (the download tool fetches whatever it is asked for)."""
    models = config.models
    render, execution = config.render, config.render_execution
    renders = bool({"selection", "pairing"} & set(stages))
    rows = [
        ("siglip2", models.siglip_id, models.siglip_revision, "features_assignment", None, True),
        ("clip", models.clip_id, models.clip_revision, "features_assignment", None, True),
        ("minilm", models.sbert_id, models.sbert_revision, "features_assignment", None, True),
        (
            "flux2_klein_4b",
            render.model_id,
            render.model_revision,
            "selection, pairing",
            None,
            renders,
        ),
    ]
    if execution.transformer_repo:
        rows.append(
            (
                "flux2_klein_4b_fp8",
                execution.transformer_repo,
                execution.transformer_revision,
                "selection, pairing",
                execution.transformer_file,
                renders,
            )
        )
    rows.append(
        (
            "qjudger_nvfp4",
            QJUDGER.model_id,
            QJUDGER.revision,
            "audit",
            None,
            bool(config.audit.arms),
        )
    )
    generated = config.source.pool == "generated"
    redraw = SD_14 in renderers
    if generated or redraw or every_model:
        initial = config.sd_pool
        rows.append(
            (
                "sd14",
                initial.model_id,
                initial.model_revision,
                "prepare (generated pool), pairing (SD1.4 redraw)",
                None,
                generated or redraw,
            )
        )
    for name, model, revision in config.captioner_recipe.pinned_snapshots():
        # The captioner's own models (the ViECap language model): listed only for a profile that
        # trains it, so that the list of every other profile and of the download tool is unchanged.
        rows.append(
            (name, model, revision, "training, evaluation", None, True),
        )
    return [
        {
            "name": name,
            "model": model,
            "revision": revision,
            "needed_by": needed_by,
            "needed": bool(needed),
            "file": filename,
        }
        for name, model, revision, needed_by, filename, needed in rows
    ]
