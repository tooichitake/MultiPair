"""The only module that opens run records: one reader per record kind.

``KINDS`` lists every file of a run tree the report reads, where it is below the run directory,
how it is parsed and which stage writes it, so a missing file stops with the command that makes it
(``MissingRecordError``). ``Records`` opens them for a study, hashes every file it opens (the
manifest names the SHA-256 of each input of each output), reads the receipt of the stage that wrote
a record once and refuses the record unless the receipt says ``complete``
(``StageNotCompleteError``: a failed or running rerun leaves the records of an earlier attempt
beside it), and checks that the records that carry the
protocol record's SHA-256 were written under the record that lists the profile and the arm they
belong to (``WrongProtocolError``). The inputs
folder (``literature.csv``, ``history.csv``, ``examples.json``) is opened here too, and checked by
``report.inputs``. No other module of the package opens a file below a run directory.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.feature_store import FeatureStore
from ..registry import STAGES
from ..utils.env import resolve
from ..utils.integrity import sha256_file
from ..utils.io import read_json, read_jsonl, shard_paths
from .errors import (
    BadInputError,
    ChangedFileError,
    MissingInputError,
    MissingRecordError,
    StageNotCompleteError,
    WrongProtocolError,
)
from .study import Profile, Study

_STAGE_DIRECTORY = {spec.name: spec for spec in STAGES}
_INTEGER = re.compile(r"-?\d+")


@dataclass(frozen=True)
class Kind:
    """A record kind: its path below the run directory (``{captioner}``, ``{arm}``, ``{seed}``,
    ``{domain}``, ``{dataset}``, ``{split}`` and ``{method}`` are filled by the caller), how it is
    parsed, the stage that writes it and whether it carries ``protocol_sha256``."""

    template: str
    parse: str  # json | jsonl | csv | npz | shards (a directory of ``part-*.jsonl``)
    stage: str
    protocol: bool = False


_EVALUATION = "06_evaluation/{captioner}/{arm}"
_READING = _EVALUATION + "/seed_{seed}/{domain}"
_PAIRING = "04_pairing/{arm}"
_SELECTION_ANALYSIS = _PAIRING + "/metrics"
KINDS: dict[str, Kind] = {
    # stage 01
    "prepare_summary": Kind("01_prepare/summary.json", "json", "prepare"),
    "benchmark_images": Kind(
        "01_prepare/benchmarks/{dataset}/{split}/images.jsonl", "jsonl", "prepare"
    ),
    "benchmark_references": Kind(
        "01_prepare/benchmarks/{dataset}/{split}/references.json", "json", "prepare"
    ),
    "benchmark_metadata": Kind(
        "01_prepare/benchmarks/{dataset}/{split}/metadata.json", "json", "prepare"
    ),
    "captions": Kind("01_prepare/tables/captions.jsonl", "jsonl", "prepare"),
    "images": Kind("01_prepare/tables/images.jsonl", "jsonl", "prepare"),
    # stage 02: the baselines' data-side metrics
    "baseline_metrics": Kind(
        "02_features_assignment/metrics/{method}.json", "json", "features_assignment"
    ),
    "baseline_arrays": Kind(
        "02_features_assignment/metrics/{method}.npz", "npz", "features_assignment"
    ),
    "baseline_exposure": Kind(
        "02_features_assignment/metrics/exposure.csv", "csv", "features_assignment"
    ),
    "baseline_pairs": Kind(
        "02_features_assignment/methods/{method}/pairs.npz", "npz", "features_assignment"
    ),
    "pool_features": Kind(
        "02_features_assignment/features/index.json", "json", "features_assignment"
    ),
    # stage 03
    "selection_summary": Kind("03_selection/summary.json", "json", "selection"),
    "pilot_renders": Kind("03_selection/pilot/renders.json", "json", "selection"),
    # stage 04
    "pairing_summary": Kind(_PAIRING + "/summary.json", "json", "pairing"),
    "pairing_identity": Kind(_PAIRING + "/identity.json", "json", "pairing"),
    "pairing_arrays": Kind(_PAIRING + "/metrics/all.npz", "npz", "pairing"),
    "pairing_exposure": Kind(_PAIRING + "/metrics/exposure.csv", "csv", "pairing"),
    "pairing_pairs": Kind(_PAIRING + "/pairs.npz", "npz", "pairing"),
    "pairing_renders": Kind(_PAIRING + "/renders.npz", "npz", "pairing"),
    "render_gain": Kind(_PAIRING + "/metrics/render_gain.npz", "npz", "pairing"),
    "arm_features": Kind(_PAIRING + "/features/index.json", "json", "pairing"),
    "front_end": Kind(_PAIRING + "/front_end.json", "json", "pairing"),
    "selection_analysis": Kind(_SELECTION_ANALYSIS + "/selection_analysis.json", "json", "pairing"),
    "gain_hist": Kind(_SELECTION_ANALYSIS + "/gain_hist.csv", "csv", "pairing"),
    # stage 05
    "training_summary": Kind(
        "05_training/{captioner}/{arm}/summary.json", "json", "training", protocol=True
    ),
    "job": Kind(
        "05_training/{captioner}/{arm}/seed_{seed}/job.json", "json", "training", protocol=True
    ),
    "predictions": Kind(
        "05_training/{captioner}/{arm}/seed_{seed}/windows/window_{window}/{dataset}/"
        "predictions.jsonl",
        "jsonl",
        "training",
    ),
    # stage 06
    "readings": Kind(_EVALUATION + "/readings.csv", "csv", "evaluation"),
    "windows": Kind(_EVALUATION + "/windows.csv", "csv", "evaluation"),
    "chosen_windows": Kind(_EVALUATION + "/selection.csv", "csv", "evaluation"),
    "evaluation_summary": Kind(_EVALUATION + "/summary.json", "json", "evaluation", protocol=True),
    "window": Kind(_READING + "/window.json", "json", "evaluation"),
    "corpus": Kind(_READING + "/scores/corpus.json", "json", "evaluation"),
    "per_image": Kind(_READING + "/scores/per_image.npz", "npz", "evaluation"),
    "extended": Kind(_READING + "/extended.json", "json", "evaluation"),
    "extended_per_image": Kind(_READING + "/extended_per_image.npz", "npz", "evaluation"),
    "extended_lists": Kind(_READING + "/extended_lists.jsonl", "jsonl", "evaluation"),
    # stage 07
    "judge": Kind("07_audit/{arm}/judge.json", "json", "audit"),
    "audit_panel": Kind("07_audit/{arm}/panel.json", "json", "audit"),
    "judge_records": Kind("07_audit/judge/records", "shards", "audit"),
}
_RECEIPT_DIRECTORY = {
    "prepare": "01_prepare",
    "features_assignment": "02_features_assignment",
    "selection": "03_selection",
    "pairing": "04_pairing/{arm}",
    "training": "05_training/{captioner}/{arm}",
    "evaluation": "06_evaluation/{captioner}/{arm}",
    "audit": "07_audit",
}
for _stage, _directory in _RECEIPT_DIRECTORY.items():
    KINDS[f"receipt:{_stage}"] = Kind(_directory + "/receipt.json", "json", _stage)
    KINDS[f"invocations:{_stage}"] = Kind(_directory + "/invocations.jsonl", "jsonl", _stage)


def number(text: str) -> Any:
    """A CSV cell as the number it is: an integer, a float, ``None`` for an empty cell, else the
    text (an arm id, ``mean``)."""
    if text == "":
        return None
    if _INTEGER.fullmatch(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {key: number(value) for key, value in row.items()} for row in csv.DictReader(stream)
        ]


_PARSERS: dict[str, Callable[[Path], Any]] = {
    "json": read_json,
    "jsonl": lambda path: list(read_jsonl(path)),
    "csv": csv_rows,
    "npz": lambda path: dict(np.load(path)),
}


def command(profile: str, stage: str, arm: str | None = None) -> str:
    """The runner command that makes the record of ``stage`` (of ``arm``) for ``profile``."""
    method = (
        f" --method {arm}" if arm is not None and _STAGE_DIRECTORY[stage].scope == "arm" else ""
    )
    return f"python -m caption_curation.run --config {profile}{method} --stage {stage} --resume"


@dataclass
class Collected:
    """What a block of reads opened: the files with their SHA-256 and the kinds of the records."""

    files: dict[str, str] = field(default_factory=dict)
    kinds: set[str] = field(default_factory=set)


class Records:
    """The run records of a study and the files of its inputs folder, opened through ``get`` and
    ``input_file``; ``reads`` is the SHA-256 of every file opened so far, by path from the project
    root (or the absolute path of a file outside it)."""

    def __init__(self, study: Study, inputs: Path | None = None) -> None:
        self.study = study
        self.inputs = inputs
        self.reads: dict[str, str] = {}
        self._collectors: list[Collected] = []
        self._complete: set[Path] = set()  # the receipts already read and found complete

    # ---- paths ---------------------------------------------------------------------------------

    def _path(self, profile: Profile, kind: str, fields: dict[str, Any]) -> Path:
        return profile.directory / KINDS[kind].template.format(**fields)

    def _name(self, path: Path) -> str:
        try:
            return path.relative_to(self.study.root).as_posix()
        except ValueError:
            return path.as_posix()

    def _command(self, profile: Profile, kind: str, fields: dict[str, Any]) -> str:
        captioner = fields.get("captioner")
        entry = profile.entry(captioner) if captioner else None
        entry = entry or profile.captioners[0]
        arm = fields.get("arm")
        file = entry.record(arm).profile if arm in entry.arms else entry.profile
        return command(file, KINDS[kind].stage, arm)

    # ---- reading -------------------------------------------------------------------------------

    def _register(self, path: Path, kind: str | None = None) -> None:
        name = self._name(path)
        if name not in self.reads:
            self.reads[name] = sha256_file(path)
        for collector in self._collectors:
            collector.files[name] = self.reads[name]
            if kind is not None:
                collector.kinds.add(kind)

    def _open(self, profile: Profile, kind: str, fields: dict[str, Any]) -> Path:
        """The file of a record kind, which must exist; it joins ``reads``."""
        path = self._path(profile, kind, fields)
        if not path.is_file():
            raise MissingRecordError(
                self._name(path),
                stage=KINDS[kind].stage,
                command=self._command(profile, kind, fields),
            )
        if kind.startswith("receipt:"):
            self._require_complete(profile, kind, fields)
        else:
            self._require_complete(profile, f"receipt:{KINDS[kind].stage}", fields)
        self._register(path, kind)
        return path

    def _require_complete(self, profile: Profile, receipt: str, fields: dict[str, Any]) -> None:
        """The receipt of kind ``receipt`` says ``complete``. It is read once and joins ``reads``
        (without a record kind: the outputs do not declare it)."""
        path = self._path(profile, receipt, fields)
        if path in self._complete:
            self._register(path)  # the output that reads it again names it too
            return
        spec = KINDS[receipt]
        command = self._command(profile, receipt, fields)
        if not path.is_file():
            raise MissingRecordError(self._name(path), stage=spec.stage, command=command)
        self._register(path)
        status = read_json(path).get("status")
        if status != "complete":
            raise StageNotCompleteError(
                self._name(path), stage=spec.stage, status=status, command=command
            )
        self._complete.add(path)

    def get(self, profile: Profile, kind: str, **fields: Any) -> Any:
        """The parsed record of ``kind`` for ``profile`` (``fields`` fill the path template); a
        missing file is a ``MissingRecordError``, a record of another protocol a
        ``WrongProtocolError`` (the record in force is the one that lists the arm's profile)."""
        path = self._open(profile, kind, fields)
        spec = KINDS[kind]
        value = _PARSERS[spec.parse](path)
        if spec.protocol:
            found = value.get("protocol_sha256")
            expected = profile.entry(fields["captioner"]).record(fields["arm"]).protocol_sha256
            if found != expected:
                raise WrongProtocolError(self._name(path), found, expected)
        return value

    def feature_store(self, profile: Profile, kind: str, **fields: Any) -> FeatureStore:
        """The feature store of ``kind`` (``pool_features`` or ``arm_features``) of ``profile``. The
        manifest names it by the SHA-256 of its ``index.json`` (the size, inode and time of every
        array file stand in it) and of its row maps; the arrays are never hashed or loaded whole:
        they are read through memory maps in bounded blocks."""
        index = self.get(profile, kind, **fields)
        directory = self._path(profile, kind, fields).parent
        for array in index["arrays"].values():
            if array.get("row_map"):
                self._register(directory / array["row_map"])
        return FeatureStore(directory, index)

    def stream(self, profile: Profile, kind: str, **fields: Any) -> Iterator[Any]:
        """The rows of a JSONL record one at a time (the stage-01 tables are too large to hold as
        parsed rows). The file joins ``reads`` when the stream starts."""
        path = self._open(profile, kind, fields)
        yield from read_jsonl(path)

    def shards(self, profile: Profile, kind: str, **fields: Any) -> Iterator[Any]:
        """The rows of a record kept as shards (``part-<n>.jsonl`` in a directory), in write
        order; every shard joins ``reads`` as it is opened and the stage's receipt must say
        ``complete``."""
        directory = self._path(profile, kind, fields)
        paths = shard_paths(directory)
        if not paths:
            raise MissingRecordError(
                self._name(directory),
                stage=KINDS[kind].stage,
                command=self._command(profile, kind, fields),
            )
        self._require_complete(profile, f"receipt:{KINDS[kind].stage}", fields)
        for path in paths:
            self._register(path, kind)
            yield from read_jsonl(path)

    def rows(
        self, profile: Profile, kind: str, wanted: Iterable[int], **fields: Any
    ) -> dict[int, dict[str, Any]]:
        """The records of some rows of a JSONL table (row ``r`` is line ``r``: the caption and
        image tables of stage 01, whose files are too large to parse for a few rows): the file is
        streamed up to the last wanted row and only the wanted lines are parsed."""
        path = self._open(profile, kind, fields)
        pending = {int(row) for row in wanted}
        found: dict[int, dict[str, Any]] = {}
        if pending:
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream):
                    if number in pending:
                        found[number] = json.loads(line)
                        pending.discard(number)
                        if not pending:
                            break
        if pending:
            raise BadInputError(
                self._name(path),
                f"has no row {sorted(pending)[:3]}",
                repair="Use rows of the table (the caption rows of the stage-01 tables of this "
                "profile)",
            )
        return found

    def predictions(
        self, profile: Profile, captioner: str, arm: str, seed: int, domain: str
    ) -> dict[str, str]:
        """The captions of a fit at the window stage 06 chose for ``domain``, by image id: the
        stored predictions ``window.json`` names, which must be the file the reading was scored
        from (its SHA-256)."""
        fields = {"captioner": captioner, "arm": arm, "seed": seed, "domain": domain}
        window = self.get(profile, "window", **fields)
        stored = {
            "captioner": captioner,
            "arm": arm,
            "seed": seed,
            "dataset": window["benchmark"],
            "window": f"{window['window']:02d}",
        }
        path = self._open(profile, "predictions", stored)
        if self._name(path) != window["predictions"]:
            raise BadInputError(
                self._name(path),
                f"is not the file {window['predictions']} that window.json of the reading names",
                repair="Run stage 06 of the arm again (python -m caption_curation.run ... "
                "--stage evaluation --resume)",
            )
        found = self.reads[self._name(path)]
        if found != window["predictions_sha256"]:
            raise ChangedFileError(
                path, found, window["predictions_sha256"], record="window.json of the reading"
            )
        return {row["image_id"]: row["caption"] for row in _PARSERS["jsonl"](path)}

    def annotation(self, profile: Profile, dataset: str, split: str) -> Path:
        """The annotation file stage 01 read for a benchmark split (the Karpathy release of COCO
        or Flickr30k), as its ``metadata.json`` names it: the file must still have the SHA-256
        the stage recorded (``ChangedFileError``); it joins ``reads``."""
        metadata = self.get(profile, "benchmark_metadata", dataset=dataset, split=split)
        recorded = metadata["images"]
        path = resolve(self.study.root, recorded["annotation"])
        if not path.is_file():
            raise BadInputError(
                f"01_prepare/benchmarks/{dataset}/{split}/metadata.json",
                f"names the annotation file {recorded['annotation']}, which does not exist",
                repair="Restore the prepared annotation file under data/raw (python "
                "tools/prepare_resources.py), or run stage 01 again",
            )
        found = self.register(path)
        if found != recorded["annotation_sha256"]:
            raise ChangedFileError(
                path,
                found,
                recorded["annotation_sha256"],
                record=f"01_prepare/benchmarks/{dataset}/{split}/metadata.json",
            )
        return path

    def register(self, path: Path) -> str:
        """The SHA-256 of a file the report relies on (it joins ``reads``)."""
        self._register(path)
        return self.reads[self._name(path)]

    def input_hash(self, name: str) -> str:
        """The SHA-256 of an input file already read."""
        assert self.inputs is not None
        return self.reads[self._name(self.inputs / name)]

    def input_file(self, name: str, *, what: str) -> Path:
        """A file of the inputs folder (it must exist); it joins ``reads``."""
        if self.inputs is None:
            raise MissingInputError(name, what=f"{what}: no --inputs folder was given")
        path = self.inputs / name
        if not path.is_file():
            raise MissingInputError(path, what=what)
        self._register(path)
        return path

    @contextmanager
    def collecting(self) -> Iterator[Collected]:
        """The files (with their SHA-256) and the record kinds opened inside the block, also those
        an earlier block opened: what an output of the manifest read."""
        seen = Collected()
        self._collectors.append(seen)
        try:
            yield seen
        finally:
            self._collectors.remove(seen)


def require_columns(path: str, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    """The record has these columns (a stage that renamed one must be read again by name)."""
    missing = [name for name in columns if rows and name not in rows[0]]
    if missing:
        raise BadInputError(
            path,
            f"the columns {missing} are missing",
            repair="Write the record again with the stage of this code version",
        )
