"""The writer of the synthetic run tree: every record of every stage of every arm, for a study of
several sources and both captioners, with deterministic numbers.

It is for the unit tests of ``caption_curation.report``: it writes exactly the files and fields of
``report.read.KINDS`` (and nothing else), so a test can remove one file or change one field and
see the typed error. The numbers are made up but stay consistent (a pair count equals its
histogram, a selection analysis names the main arm's hashes, a window ends at its milestone). The
directories come from the registry and ``stages.layout`` (``paths``); a test may override the
CIDEr of a fit (``cider``) and the judge's reading of a stratum (``rated``).
"""

from __future__ import annotations

import json
from pathlib import Path

from caption_curation.config.run import RUNS_DIRECTORY
from caption_curation.registry import (
    MAIN_METHOD,
    METHOD_NAMES,
    PCMNET_METHOD,
    SYNC_METHOD,
    method_spec,
)
from caption_curation.report.study import ArmRecord, CaptionerEntry, Profile, ProtocolRecord, Study
from fakes import report_pairs, report_pictures
from fakes import report_paths as paths
from fakes.profiles import CONTROL_ARMS
from fakes.report_records import SourceSpec, invocation_log

from .audit import ONE_IMAGE_ARM, rated, write_audit, write_judge_records
from .fits import cider, write_fits
from .pairing import write_pairing
from .source import write_baseline, write_prepare, write_selection

METRICS = ("Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")
PROTOCOL_SHA = "p" * 64
CONTROLS_SHA = "c" * 64  # the second record: the control arms of the COCO profile train under it


class TreeWriter:
    """Writes the records of a study below ``root``/runs/<study_id>/<run>."""

    def __init__(self, root: Path, spec: dict[str, SourceSpec], *, smoke: bool = True) -> None:
        self.root, self.spec, self.smoke = root, spec, smoke
        self.study_id = "synthetic"

    def protocol_sha256(self, arm: str) -> str | None:
        """The SHA-256 of the protocol record the arm was trained under (none in smoke mode)."""
        if self.smoke:
            return None
        return CONTROLS_SHA if arm in CONTROL_ARMS else PROTOCOL_SHA

    def directory(self, source: str) -> Path:
        return self.root / RUNS_DIRECTORY / self.study_id / self.spec[source].run

    def study(self) -> Study:
        profiles = tuple(
            Profile(
                source,
                spec.run,
                self.directory(source),
                tuple(
                    CaptionerEntry(
                        captioner,
                        f"configs/{source}-{captioner}.toml",
                        arms,
                        spec.seeds,
                        spec.windows,
                        spec.benchmarks,
                        METRICS,
                        spec.extended,
                        spec.audit_arms if index == 0 else (),
                        tuple(
                            ArmRecord(
                                arm,
                                f"configs/{source}-{captioner}"
                                + ("-controls" if arm in CONTROL_ARMS else "")
                                + ".toml",
                                self.protocol_sha256(arm),
                            )
                            for arm in arms
                        ),
                    )
                    for index, (captioner, arms) in enumerate(spec.captioners.items())
                ),
            )
            for source, spec in self.spec.items()
        )
        records = ()
        if not self.smoke:
            records = (
                ProtocolRecord(self.root / "protocol.json", PROTOCOL_SHA),
                ProtocolRecord(self.root / "protocol-controls.json", CONTROLS_SHA),
            )
            for record in records:
                record.path.write_text("{}", encoding="utf-8")
        return Study(self.root, self.study_id, self.smoke, records, profiles)

    def write(self) -> Study:
        for source, spec in self.spec.items():
            self.write_profiles(source, spec)
            self.write_source(source, spec)
        return self.study()

    def write_profiles(self, source: str, spec: SourceSpec) -> None:
        """The profile file of every captioner of a source (the report resolves them again)."""
        for index, (captioner, arms) in enumerate(spec.captioners.items()):
            audit = spec.audit_arms if index == 0 else ()
            lines = [
                "[experiment]",
                f'study_id = "{self.study_id}"',
                f'run = "{spec.run}"',
                "",
                "[source]",
                f'name = "{source}"',
                f'pool = "{"generated" if source in ("cc3m", "ss1m") else "released"}"',
                "",
                "[training]",
                f'captioner = "{captioner}"',
                f"methods = {json.dumps(list(arms))}",
                f"seeds = {json.dumps(list(spec.seeds))}",
                f"windows = {spec.windows}",
                "",
                "[evaluation]",
                f"benchmarks = {json.dumps(list(spec.benchmarks))}",
                f"extended_metrics = {json.dumps(spec.extended)}",
                "",
                "[audit]",
                f"arms = {json.dumps(list(audit))}",
            ]
            path = self.root / f"configs/{source}-{captioner}.toml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_source(self, source: str, spec: SourceSpec) -> None:
        run = self.directory(source)
        arms = sorted({arm for listed in spec.captioners.values() for arm in listed})
        write_prepare(self.root, run, spec)
        if spec.pictures:
            report_pictures.write_tables(self.root, run, source)
        else:
            report_pictures.write_captions(run)
        for stage in ("prepare", "features_assignment", "selection"):
            invocation_log(paths.stage(run, stage))
        write_selection(run)
        for arm in arms:
            if method_spec(arm).pairing is None:
                write_baseline(run, arm, source)
            else:
                write_pairing(run, arm, source)
            self.write_pairs(run, arm, source, spec.pictures)
        for captioner, listed in spec.captioners.items():
            for arm in listed:
                write_fits(
                    self.root,
                    run,
                    source,
                    spec,
                    captioner,
                    arm,
                    self.protocol_sha256(arm),
                    self.cider,
                )
        if spec.audit_arms:
            invocation_log(paths.stage(run, "audit"))  # the audit is one stage of the source
        for arm in spec.audit_arms:
            write_audit(run, source, arm, spec, self.rated)
        if spec.pictures and MAIN_METHOD in spec.audit_arms and ONE_IMAGE_ARM in arms:
            write_judge_records(run)  # the ratings of the main arm and of its one-image control

    def write_pairs(self, run: Path, arm: str, source: str, pictures: bool) -> None:
        """The pairs of an arm and, for a source with pictures, the pictures and image vectors the
        example figures and the similarity of the images read."""
        recipe = method_spec(arm).pairing
        if recipe is None:
            if arm == SYNC_METHOD:
                report_pictures.write_sync_pairs(run, arm)
            else:
                report_pairs.write_original_pairs(run, arm)
        else:
            if pictures:
                report_pictures.write_arm_pictures(self.root, run, source, arm, recipe)
            else:
                report_pairs.write_arm_pairs(run, arm, recipe)
            report_pairs.write_vectors(run, arm, recipe)

    def cider(self, source, arm, captioner, domain, seed, window):
        """The CIDEr of a fit at a window (a test overrides it to set the cells)."""
        return cider(source, arm, captioner, domain, seed, window)

    @staticmethod
    def rated(source: str, arm: str, stratum: str) -> dict:
        """What the judge file holds for an arm's pairs of a stratum (a test overrides it)."""
        return rated(source, arm, stratum)


def paper_spec() -> dict[str, SourceSpec]:
    """The study of the paper: COCO with every arm (and the core arms with the second captioner),
    and the three other sources with the core arms; every source has the pictures the example
    figures read (the supplement's pairs figure draws from all four)."""
    core = (SYNC_METHOD, PCMNET_METHOD, MAIN_METHOD)
    trained = tuple(name for name in METHOD_NAMES if name != "flow")
    return {
        "coco": SourceSpec(
            "coco",
            {"pcmnet": trained, "viecap": core},
            audit_arms=core,
            pictures=True,
        ),
        "flickr30k": SourceSpec(
            "flickr30k",
            {"pcmnet": core},
            benchmarks=("flickr30k", "coco", "nocaps"),
            audit_arms=core,
            pictures=True,
        ),
        "cc3m": SourceSpec(
            "cc3m", {"pcmnet": core}, benchmarks=("coco",), audit_arms=core, pictures=True
        ),
        "ss1m": SourceSpec(
            "ss1m", {"pcmnet": core}, benchmarks=("coco",), audit_arms=core, pictures=True
        ),
    }
