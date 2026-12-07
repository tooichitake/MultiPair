"""The study of a report, read from the protocol records in force or from smoke profiles.

``study_from_protocols`` is the formal report: the profiles are those of the protocol records
(``protocols/r22-protocol.json`` and any further record of the same study), each is resolved again
and must still equal its entry in its record in every field stage 05 checks
(``protocol.CHECKED``), so the hyper-parameters the report prints are the ones the fits were
trained with. Two profiles of one run tree that train one captioner (the arms of a later record
beside those of the first) become one entry of the run tree (``CaptionerEntry.joined``).
``study_from_profiles`` is the smoke report: profiles with ``[experiment] smoke = true`` and no
record.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..config import Config
from ..context import load_project_config
from ..protocol import CHECKED, SCHEMA, profile_key, protocol_entry
from ..utils.integrity import sha256_file
from ..utils.io import read_json
from .errors import BadInputError, ProfileChangedError
from .study import ArmRecord, CaptionerEntry, Profile, ProtocolRecord, Study


def captioner_entry(
    config: Config, profile: str, arms: Sequence[str], protocol_sha256: str | None
) -> CaptionerEntry:
    """The arms ``config`` trains, each with this profile and the SHA-256 of its record."""
    return CaptionerEntry(
        captioner=config.training.captioner,
        profile=profile,
        arms=tuple(arms),
        seeds=tuple(config.training.seeds),
        windows=config.training.windows,
        benchmarks=tuple(config.evaluation.benchmarks),
        metrics=tuple(config.evaluation.metrics),
        extended_metrics=config.evaluation.extended_metrics,
        audit_arms=tuple(config.audit.arms),
        records=tuple(ArmRecord(arm, profile, protocol_sha256) for arm in arms),
    )


def _profiles(
    root: Path, study_id: str, entries: list[tuple[str, str, CaptionerEntry]]
) -> tuple[Profile, ...]:
    """The run trees of ``entries`` (source, run, entry): one ``Profile`` per source, in order of
    first appearance, one entry per captioner (the profiles of one captioner are joined)."""
    grouped: dict[str, tuple[str, dict[str, CaptionerEntry]]] = {}
    for source, run, entry in entries:
        previous_run, listed = grouped.setdefault(source, (run, {}))
        if previous_run != run:
            raise BadInputError(
                entry.profile,
                f"the source {source} has the runs {previous_run} and {run}",
                repair="Give the profiles of one source one run (the second captioner trains in "
                "the run tree of the first)",
            )
        found = listed.get(entry.captioner)
        listed[entry.captioner] = entry if found is None else found.joined(entry)
    return tuple(
        Profile(source, run, root / "runs" / study_id / run, tuple(listed.values()))
        for source, (run, listed) in grouped.items()
    )


def study_from_protocols(root: Path, protocols: Sequence[Path]) -> Study:
    """The study of the protocol records ``protocols`` (formal mode): all of one study."""
    entries: list[tuple[str, str, CaptionerEntry]] = []
    records: list[ProtocolRecord] = []
    study_ids: dict[str, Path] = {}
    for protocol in protocols:
        record = read_json(protocol)
        if record.get("schema") != SCHEMA:
            raise BadInputError(
                protocol,
                f"the schema is {record.get('schema')!r}, not {SCHEMA!r}",
                repair="Write the record with tools/write_protocol.py of this code version",
            )
        study_ids.setdefault(record["study_id"], protocol)
        if len(study_ids) > 1:
            raise BadInputError(
                protocol,
                f"the records belong to the studies {sorted(study_ids)}",
                repair="Report the records of one study together",
            )
        digest = sha256_file(protocol)
        records.append(ProtocolRecord(protocol, digest))
        for key, stored in record["profiles"].items():
            config = load_project_config(key, root)
            current = protocol_entry(config, root)
            differing = [name for name in CHECKED if stored.get(name) != current[name]]
            if differing:
                raise ProfileChangedError(key, differing)
            entry = captioner_entry(config, key, stored["arms"], digest)
            entries.append((stored["source"], stored["run"], entry))
    study_id = next(iter(study_ids))
    return Study(
        root=root,
        study_id=study_id,
        smoke=False,
        protocols=tuple(records),
        profiles=_profiles(root, study_id, entries),
    )


def study_from_profiles(root: Path, profiles: Sequence[Path]) -> Study:
    """The study of smoke profiles (smoke mode): no protocol record, records carry no hash."""
    configs = [(path, load_project_config(path, root)) for path in profiles]
    for path, config in configs:
        if not config.experiment.smoke:
            raise BadInputError(
                path,
                "is not a smoke profile ([experiment] smoke = true)",
                repair="Report a formal study from its protocol record (--protocol)",
            )
    study_ids = {config.experiment.study_id for _, config in configs}
    if len(study_ids) != 1:
        raise BadInputError(
            profiles[0],
            f"the profiles belong to the studies {sorted(study_ids)}",
            repair="Report the profiles of one study together",
        )
    entries = [
        (
            config.source.name,
            config.run_name,
            captioner_entry(config, profile_key(config, root), config.training.methods, None),
        )
        for _, config in configs
    ]
    study_id = study_ids.pop()
    return Study(
        root=root,
        study_id=study_id,
        smoke=True,
        protocols=(),
        profiles=_profiles(root, study_id, entries),
    )
