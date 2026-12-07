"""The study the report describes: its profiles, captioners and arms, and what an output needs.

A *profile* of the report is one run tree (``runs/<study_id>/<run>``), named by its source (coco,
flickr30k, cc3m, ss1m): the two captioners of a source train in the same tree and are two
``CaptionerEntry`` of it, one per profile file of the protocol record. The study comes from the
protocol records in force (formal) or from smoke profiles (``studies.study_from_protocols`` and
``studies.study_from_profiles``); this module only holds the values and answers whether an output's
requirements are met. No file is opened here.

A study may have several protocol records (``ProtocolRecord``), each naming the profiles that train
under it. Two profiles of one run tree that train the same captioner become one ``CaptionerEntry``
whose arms are the union of theirs, provided the arms are disjoint; each arm keeps the record and
the profile file it was trained under (``ArmRecord``), which is what a record file of the arm is
checked against.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ..registry import CAPTIONER_NAMES, METHOD_NAMES
from .errors import BadInputError


@dataclass(frozen=True)
class ProtocolRecord:
    """A protocol record in force: its file and the SHA-256 of that file."""

    path: Path
    sha256: str


@dataclass(frozen=True)
class ArmRecord:
    """The profile file that trains an arm and the protocol record that file is listed in (the
    SHA-256 the arm's fits carry; ``None`` for a smoke profile, which has no record)."""

    arm: str
    profile: str
    protocol_sha256: str | None


@dataclass(frozen=True)
class CaptionerEntry:
    """The arms one captioner trains in a run tree: one profile file, or the union of several
    profile files with disjoint arms (``joined``)."""

    captioner: str  # pcmnet | viecap
    profile: str  # the profile file, as the protocol record keys it (smoke: as given)
    arms: tuple[str, ...]  # registered arms, in the order of the runs
    seeds: tuple[int, ...]
    windows: int
    benchmarks: tuple[str, ...]  # [evaluation] benchmarks; the first is the source's own
    metrics: tuple[str, ...]
    extended_metrics: bool
    audit_arms: tuple[str, ...]  # [audit] arms of the profile file, in audit order
    records: tuple[ArmRecord, ...] = ()  # the profile and record of every arm (see ``record``)

    def __post_init__(self) -> None:
        if self.captioner not in CAPTIONER_NAMES:
            raise BadInputError(
                self.profile,
                f"the captioner {self.captioner!r} is not registered {CAPTIONER_NAMES}",
                repair="Use a profile that trains a registered captioner",
            )
        unknown = [arm for arm in self.arms if arm not in METHOD_NAMES]
        if unknown:
            raise BadInputError(
                self.profile,
                f"the arms {unknown} are not registered",
                repair="Use the arms of caption_curation.registry.METHODS",
            )

    def record(self, arm: str) -> ArmRecord:
        """The profile file and protocol record of ``arm``; an entry that lists none is one smoke
        profile without a record."""
        return next(
            (item for item in self.records if item.arm == arm), ArmRecord(arm, self.profile, None)
        )

    def joined(self, other: CaptionerEntry) -> CaptionerEntry:
        """This entry and another profile file of the same run tree and captioner as one: the arms
        are the union (they must be disjoint), everything else must agree."""
        for name in ("seeds", "windows", "benchmarks", "metrics", "extended_metrics"):
            if getattr(self, name) != getattr(other, name):
                raise BadInputError(
                    other.profile,
                    f"trains {self.captioner} in the run tree of {self.profile} with other "
                    f"{name} ({getattr(other, name)} against {getattr(self, name)})",
                    repair=f"Give the two profiles the same {name}, or another run tree",
                )
        shared = [arm for arm in other.arms if arm in self.arms]
        if shared:
            raise BadInputError(
                other.profile,
                f"trains the arms {shared} that {self.profile} trains in the same run tree with "
                f"the same captioner {self.captioner}",
                repair="Two profiles of one run tree may train one captioner only with disjoint "
                "arms: take the arms out of one profile (and its protocol record)",
            )
        return replace(
            self,
            arms=(*self.arms, *other.arms),
            audit_arms=tuple(dict.fromkeys((*self.audit_arms, *other.audit_arms))),
            records=(
                *(self.records or tuple(ArmRecord(arm, self.profile, None) for arm in self.arms)),
                *(
                    other.records
                    or tuple(ArmRecord(arm, other.profile, None) for arm in other.arms)
                ),
            ),
        )


@dataclass(frozen=True)
class Profile:
    """One run tree: a source, the directory of its records and the captioners trained in it."""

    source: str
    run: str  # the name of the run tree (the source's, or a smoke run's own)
    directory: Path  # runs/<study_id>/<run>
    captioners: tuple[CaptionerEntry, ...]

    def __post_init__(self) -> None:
        names = [entry.captioner for entry in self.captioners]
        if len(set(names)) != len(names):
            raise BadInputError(
                str(self.directory),
                f"two profiles of the run {self.run} train the captioner {names}",
                repair="List one profile per captioner and run in the protocol record",
            )

    def entry(self, captioner: str) -> CaptionerEntry | None:
        return next((entry for entry in self.captioners if entry.captioner == captioner), None)

    def arms(self) -> tuple[str, ...]:
        """Every arm any captioner of the run trains, in registry order."""
        trained = {arm for entry in self.captioners for arm in entry.arms}
        return tuple(arm for arm in METHOD_NAMES if arm in trained)

    def audited_arms(self) -> tuple[str, ...]:
        """The arms any profile file of the run audits, in audit order."""
        return tuple(dict.fromkeys(arm for entry in self.captioners for arm in entry.audit_arms))


@dataclass(frozen=True)
class Need:
    """One requirement of an output: a captioner of a source with arms, benchmarks, metrics (the
    official names of ``[evaluation] metrics``), arms audited (``[audit] arms`` of the source's
    profile files) and, when the output reads the extended metrics,
    ``[evaluation] extended_metrics``."""

    source: str
    captioner: str = "pcmnet"
    arms: tuple[str, ...] = ()
    benchmarks: tuple[str, ...] = ()
    extended: bool = False
    metrics: tuple[str, ...] = ()
    audited: tuple[str, ...] = ()

    def unmet(self, study: Study) -> list[str]:
        """What of this requirement the study lacks (empty when it is met)."""
        profile = study.profile(self.source)
        if profile is None:
            return [f"the profile {self.source}"]
        entry = profile.entry(self.captioner)
        if entry is None:
            return [f"the captioner {self.captioner} of {self.source}"]
        where = f"{self.source}/{self.captioner}"
        lacking = [f"the arm {arm} of {where}" for arm in self.arms if arm not in entry.arms]
        lacking += [
            f"the benchmark {name} of {where}"
            for name in self.benchmarks
            if name not in entry.benchmarks
        ]
        lacking += [
            f"the metric {name} of {where}" for name in self.metrics if name not in entry.metrics
        ]
        if self.extended and not entry.extended_metrics:
            lacking.append(f"extended metrics of {where}")
        lacking += [
            f"the audit of the arm {arm} of {self.source}"
            for arm in self.audited
            if arm not in profile.audited_arms()
        ]
        return lacking


@dataclass(frozen=True)
class Study:
    """The profiles of a report: the protocol records in force or the smoke profiles."""

    root: Path
    study_id: str
    smoke: bool
    protocols: tuple[ProtocolRecord, ...]  # the records in force (formal); none in smoke mode
    profiles: tuple[Profile, ...]

    def __post_init__(self) -> None:
        sources = [profile.source for profile in self.profiles]
        if len(set(sources)) != len(sources) or not sources:
            raise BadInputError(
                str(self.protocols[0].path if self.protocols else self.root),
                f"the study lists the sources {sources}: one run tree per source is needed",
                repair="Give each source one run (a smoke profile of the same source needs a "
                "report of its own)",
            )

    def profile(self, source: str) -> Profile | None:
        return next((profile for profile in self.profiles if profile.source == source), None)

    def unmet(self, needs: tuple[Need, ...]) -> list[str]:
        return [text for need in needs for text in need.unmet(self)]

    def fits(self) -> list[tuple[Profile, CaptionerEntry]]:
        """Every (profile, captioner entry), in the order of the profiles and captioners."""
        return [(profile, entry) for profile in self.profiles for entry in profile.captioners]
