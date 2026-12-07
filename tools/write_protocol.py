"""Write the protocol record of a study (CPU only, reads the profiles and the dataset catalog).

    python tools/write_protocol.py --profile configs/coco.toml [--profile configs/x.toml ...]
        [--out protocols/r22-protocol.json] [--replace]

The record is the file the profiles' ``[experiment] protocol`` names (``--out`` may repeat it and
must not name another): the profiles of one record are written together, and a profile that trains
under a record of its own (``configs/coco-controls.toml``) is written by a call of its own, which
leaves every other record as it is.

The record (``caption_curation.protocol``) names the selection rule and, per profile, what decides a
fit: the run and the source, the captioner with its recipe, network and retrieval table, the
precision, the arms, seeds and windows, the budget reference, the settings of the pair and
picture pipeline, the metrics and the benchmarks with the identity of their annotation files, and
the code identity it was written from. The settings that only say where something lives or how fast
it runs (``config.scopes.HOST_KEYS``) are not in it. Commit the profiles and the code first: the
tool refuses to write while a tracked file differs from the last commit, or while a profile, a file
it extends or the dataset catalog is not tracked by git. Stage 05
refuses to train a profile or an arm the record does not list, or a profile that differs from it.
Commit the record before the formal run. An existing record is never overwritten unless
``--replace`` is given; fits trained under the old record are then retrained (stages 05 and 06
accept fits of the record in force only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from caption_curation.protocol import record_path, write_protocol  # noqa: E402


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", action="append", required=True, help="profile, repeatable")
    parser.add_argument("--out", help="default: the record the profiles name")
    parser.add_argument("--replace", action="store_true", help="overwrite an existing record")
    args = parser.parse_args(argv)
    out = root / args.out if args.out else record_path(root, args.profile)
    if out.exists() and not args.replace:
        parser.error(f"{out} exists; pass --replace to write a new record over it")
    record = write_protocol(root, args.profile, out)
    print(f"{out}: {len(record['profiles'])} profile(s) of study {record['study_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
