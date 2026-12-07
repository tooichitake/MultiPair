"""Derive the committed fixture of the report's inputs from the real inputs folder.

    python tools/make_report_inputs_fixture.py --inputs INPUTS

``tests/fixtures/report_inputs/`` holds ``literature.csv`` and ``examples.json`` as they are and
``history.csv`` with the same keys, values, units and notes, but with the cited record replaced by
one small record of the fixture (the real records live in git-ignored folders, which a repository
test must not need). The test ``test_report_real_inputs`` resolves every ``input`` and ``history``
macro against the fixture, and, when the real folder exists, checks that the fixture still equals
it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/report_inputs"
STAND_IN = "tests/fixtures/report_inputs/records/cited-record.json"
STAND_IN_TEXT = '{"note": "stands in for the record a history row of the real inputs cites"}\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args(argv)
    (FIXTURE / "records").mkdir(parents=True, exist_ok=True)
    for name in ("literature.csv", "examples.json"):
        shutil.copyfile(args.inputs / name, FIXTURE / name)
    record = ROOT / STAND_IN
    record.write_text(STAND_IN_TEXT, encoding="utf-8")
    digest = hashlib.sha256(record.read_bytes()).hexdigest()
    with (args.inputs / "history.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = [{**row, "source_record": STAND_IN, "source_sha256": digest} for row in reader]
    with (FIXTURE / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{FIXTURE}: {len(rows)} history rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
