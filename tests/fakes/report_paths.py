"""Where the records of a stage are in the synthetic run tree: the directories come from the
registry and ``stages.layout``, so a stage that moves a record breaks the report tests."""

from __future__ import annotations

from pathlib import Path

from caption_curation.registry import stage_spec


def stage(run: Path, name: str, captioner: str | None = None) -> Path:
    """The directory of a stage below a run directory: ``NN_name``, then the captioner for a stage
    whose outputs depend on it (as ``RunContext.stage_directory``)."""
    spec = stage_spec(name)
    directory = run / spec.notebook
    if spec.per_captioner:
        if captioner is None:
            raise ValueError(f"The {name} stage is per captioner: name the captioner")
        directory /= captioner
    return directory


def arm_directory(run: Path, name: str, arm: str, captioner: str | None = None) -> Path:
    """The directory of an arm in a stage of the arms."""
    return stage(run, name, captioner) / arm
