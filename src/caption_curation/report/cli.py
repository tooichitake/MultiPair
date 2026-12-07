"""``python -m caption_curation.report``: the paper's tables and numbers from the run records.

Formal: ``--protocol protocols/r22-protocol.json [--protocol <second record>] --inputs <dir> --out
runs/paper-l6-r22/report`` builds every output of the manifest for the profiles of the protocol
records. Smoke: ``--smoke
--profile configs/coco-smoke.toml [--profile ...] --inputs <dir> --out <dir>`` builds the outputs
the smoke profiles can serve and lists the others in ``manifest.json``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from ..utils.env import project_root
from ..utils.event_log import FORMAT
from .build import build_report
from .errors import ReportError
from .studies import study_from_profiles, study_from_protocols

logger = logging.getLogger("caption_curation.report")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(
        prog="python -m caption_curation.report", description=__doc__.split("\n\n")[0]
    )
    command.add_argument(
        "--protocol",
        type=Path,
        action="append",
        default=[],
        help="a protocol record in force (formal; repeatable: the records of one study)",
    )
    command.add_argument("--smoke", action="store_true", help="report smoke profiles")
    command.add_argument(
        "--profile", type=Path, action="append", default=[], help="a smoke profile (repeatable)"
    )
    command.add_argument("--inputs", type=Path, required=True, help="the inputs folder")
    command.add_argument("--out", type=Path, required=True, help="the output directory")
    return command


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    if arguments.smoke == bool(arguments.protocol):
        parser().error("give --protocol (formal) or --smoke with --profile, not both or neither")
    if arguments.smoke and not arguments.profile:
        parser().error("--smoke needs at least one --profile")
    logging.basicConfig(level=logging.INFO, format=FORMAT, datefmt="%H:%M:%S")
    root = project_root()
    try:
        if arguments.smoke:
            study = study_from_profiles(root, arguments.profile)
        else:
            study = study_from_protocols(root, [root / path for path in arguments.protocol])
        manifest = build_report(study, arguments.inputs.resolve(), arguments.out.resolve())
    except ReportError as error:  # the message names the file and the way out
        logger.error("%s", error)
        return 1
    logger.info(
        "built %d outputs into %s (not built: %s)",
        len(manifest["outputs"]),
        arguments.out,
        sorted(manifest["not_built"]["outputs"]) or "none",
    )
    return 0
