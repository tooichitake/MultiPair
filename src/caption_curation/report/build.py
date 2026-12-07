"""Runs the manifest: builds every output in order, writes the files and ``manifest.json``.

Nothing is written before every output has been built, so a stopped report leaves the output
directory as it was. ``manifest.json`` names, for every output, its files with their SHA-256 and the
SHA-256 of every record and input file it read, with the code identity, the protocol record and the
date (the only field that differs between two builds of the same inputs). A directory that already
holds a manifest must have been built from the same inputs: a file whose SHA-256 changed since is a
``ChangedInputError``.
"""

from __future__ import annotations

import logging
import time
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from ..utils.env import source_identity
from ..utils.integrity import sha256_file
from ..utils.io import read_json, write_csv, write_json
from . import dictionary
from .errors import ChangedInputError, MissingArmError, ReportError
from .manifest import OUTPUTS
from .outputs import BuildContext, Built, Output, Row
from .paper_study import require_paper_study
from .read import Records
from .study import Study

logger = logging.getLogger(__name__)
MANIFEST = "manifest.json"
SCHEMA = "report-manifest-v1"


def _check_previous(out: Path, reads: dict[str, str]) -> None:
    """The inputs a report already in ``out`` was built from are unchanged."""
    previous = out / MANIFEST
    if not previous.is_file():
        return
    before = read_json(previous)["inputs"]
    changed = sorted(name for name, digest in reads.items() if before.get(name, digest) != digest)
    if changed:
        raise ChangedInputError(previous, changed)


def _relative(root: Path, path: Path) -> str:
    """A record's path from the project root (the path itself outside it), as the manifest names
    files."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _build_all(
    ctx: BuildContext, outputs: tuple[Output, ...]
) -> tuple[dict[str, Built], dict[str, Any], dict[str, list[str]], dict[str, str]]:
    built: dict[str, Built] = {}
    reads: dict[str, dict[str, str]] = {}
    not_built: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    for output in outputs:
        unmet = ctx.study.unmet(output.needs)
        if unmet:
            if not ctx.study.smoke:
                raise MissingArmError(output.name, unmet)
            not_built[output.name] = unmet
            continue
        logger.info("building %s", output.name)
        with ctx.records.collecting() as seen:
            result = output.builder(ctx)
        undeclared = {
            kind for kind in seen.kinds if not any(fnmatch(kind, p) for p in output.reads)
        }
        if undeclared:
            raise ReportError(
                f"The builder of {output.name} read the record kinds {sorted(undeclared)}, which "
                "its manifest entry does not declare",
                repair="Declare them in report/manifest.py (the reads of the output)",
            )
        ctx.tables.update(result.tables | result.memory)
        built[output.name], reads[output.name] = result, dict(seen.files)
        skipped |= result.skipped
    return built, reads, not_built, skipped


def _write(out: Path, outputs: dict[str, Built]) -> dict[str, dict[str, str]]:
    """Write every table, text and binary file; the SHA-256 of each file by output."""
    written: dict[str, dict[str, str]] = {}
    for name, built in outputs.items():
        files: dict[str, str] = {}
        for stem, rows in built.tables.items():
            files[f"{stem}.csv"] = _csv(out / f"{stem}.csv", rows)
        for file, text in built.texts.items():
            (out / file).parent.mkdir(parents=True, exist_ok=True)
            (out / file).write_text(text, encoding="utf-8")
            files[file] = sha256_file(out / file)
        for file, data in built.files.items():
            (out / file).parent.mkdir(parents=True, exist_ok=True)
            (out / file).write_bytes(data)
            files[file] = sha256_file(out / file)
        written[name] = files
    return written


def _csv(path: Path, rows: list[Row]) -> str:
    write_csv(path, rows)
    return sha256_file(path)


def build_report(
    study: Study, inputs: Path, out: Path, outputs: tuple[Output, ...] = OUTPUTS
) -> dict[str, Any]:
    """Build the report of ``study`` into ``out`` and return the manifest it wrote."""
    if not study.smoke:
        require_paper_study(study)
    records = Records(study, inputs)
    ctx = BuildContext(records)
    built, reads, not_built, skipped = _build_all(ctx, outputs)
    _check_previous(out, records.reads)
    out.mkdir(parents=True, exist_ok=True)
    written = _write(out, built)
    write_json(out / dictionary.FILE, dictionary.REPORT_DICTIONARY)
    manifest = {
        "schema": SCHEMA,
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study_id": study.study_id,
        "mode": "smoke" if study.smoke else "formal",
        "protocols": [
            {"path": _relative(study.root, record.path), "sha256": record.sha256}
            for record in study.protocols
        ],
        "code": source_identity(study.root),
        "profiles": [
            {
                "source": profile.source,
                "run": profile.run,
                "captioners": {
                    entry.captioner: {
                        "profile": entry.profile,
                        "arms": list(entry.arms),
                        "records": {
                            item.arm: {
                                "profile": item.profile,
                                "protocol_sha256": item.protocol_sha256,
                            }
                            for item in entry.records
                        },
                    }
                    for entry in profile.captioners
                },
            }
            for profile in study.profiles
        ],
        "inputs": dict(sorted(records.reads.items())),
        "outputs": {
            name: {
                "reads": list(next(o for o in outputs if o.name == name).reads),
                "files": written[name],
                "inputs": dict(sorted(reads[name].items())),
            }
            for name in written
        },
        "not_built": {"outputs": not_built, "macros": skipped},
    }
    write_json(out / MANIFEST, manifest)
    return manifest
