"""The protocol record: what a study fixes before its first fit, checked by stage 05.

The record of a profile is the file its ``[experiment] protocol`` names
(``protocols/r22-protocol.json`` unless the profile says otherwise); it is written by
``tools/write_protocol.py`` and committed before the profile's first fit. A study may have several
records, each listing the profiles that train under it: a profile is checked against its own record
only, and writing one record never touches another. It names the selection rule
(``evaluation.selection.RULE``), the checkpoints a fit keeps and, per profile, everything that
decides what a fit is: the run and the source, the captioner with its recipe, its network and its
retrieval table, the precision, the arms, seeds and windows, the budget reference, the settings
of the pair and picture pipeline (``METHOD_SECTIONS``), the metrics and the benchmarks with the
identity of their annotation files. The settings that only say where something lives or how fast
it runs (``config.scopes.HOST_KEYS``) are not part of it: moving a cache or a bank invalidates no
record. Stage 05 refuses to train a profile or an arm the record does not list, or a profile that
differs from it, and writes the record's SHA-256 into every ``job.json``; it also refuses a
finished fit of another record. Stage 06 reads only the fits of the record in force. The tool
refuses to write the record while a tracked file of the code differs from the last commit, and the
record names the code identity (commit, dirty flag) it was written from.

A smoke profile (``[experiment] smoke``) needs no record. What is hard: every field the record
names (``CHECKED``), and a tracked file of the code that differs from the last commit when the
record is written. What only warns (hash policy): a different ``Config.identity``, and a package
source tree that differs from the one the record was written from (its ``source_tree_sha256``; the
commit would move with the record itself): write the record as the last commit, and change no code
during the formal run.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .benchmarks import benchmark_spec
from .config import CATALOG, Config, load_catalog, profile_files, to_dict
from .config.scopes import section_view
from .context import RunContext, load_project_config
from .evaluation.selection import RULE, SELECTION_METRIC
from .ingest.benchmarks import NOCAPS_DOMAINS, annotation_file
from .ingest.catalog import Catalog
from .registry import BUDGET_REFERENCE
from .utils.env import resolve, source_identity, source_tree, tracked_changes, untracked
from .utils.integrity import require, sha256_file, warn_if_differs
from .utils.io import json_dumps, read_json, write_json

SCHEMA = "protocol-v1"
# The fields of a profile entry that stage 05 compares with the resolved profile.
CHECKED = (
    "run",
    "source",
    "captioner",
    "precision",
    "seeds",
    "windows",
    "budget_reference",
    "recipe",
    "model",
    "retrieval",
    "metrics",
    "extended_metrics",
    "benchmarks",
    "method_sections",
)
# The sections of the configuration that shape the pairs and the pictures of the pool, recorded
# whole (without the host keys) as ``method_sections``: a profile that changes one of their
# settings is another study. The record names the other sections by fields of its entries
# ([training], [evaluation] and the recipe of the captioner the profile trains) or leaves them out
# ([experiment], [audit]); tests/unit/core/test_protocol.py checks that every section of
# ``Config`` is in exactly one of the three.
METHOD_SECTIONS = (
    "source",
    "models",
    "sync",
    "sd_pool",
    "sd_pool_execution",
    "render",
    "render_execution",
    "redraw",
    "selection",
)
REPAIR = (
    "Write a new protocol record with tools/write_protocol.py and commit it; fits trained under "
    "the old record are retrained"
)
CHECKPOINTS = {
    "kept": ["best window on the source's own benchmark", "last window"],
    "content": "weights only",
}
STATEMENT = (
    "The hyper-parameters of the profiles below were not chosen on a test split. Stage 05 "
    "checks, for every fit, the arms, seeds, windows, recipe, network, retrieval table, "
    "benchmarks and the settings of the pair and picture pipeline against these profiles."
)


def profile_key(config: Config, root: Path) -> str:
    """The profile's path from the project root: the key of its entry in the record."""
    path = Path(config.path)
    return path.relative_to(root.resolve()).as_posix() if path.is_absolute() else str(path)


def benchmark_entry(root: Path, name: str, catalog: Catalog) -> dict[str, Any]:
    """One benchmark of the profile: its evaluated split, the number of images the catalog expects
    of it, the SHA-256 its annotation file has in the prepared inventory (nothing is hashed here)
    and, for a benchmark with subsets, the images of each."""
    spec = benchmark_spec(name)
    options = load_catalog(root)["evaluation"][name]
    path = annotation_file(catalog, options, name)
    subsets: dict[str, int] = {}
    if spec.loader == "nocaps":
        domains = Counter(image["domain"] for image in read_json(path)["images"])
        subsets = {NOCAPS_DOMAINS[domain]: count for domain, count in domains.items()}
    return {
        "name": name,
        "split": spec.split,
        "annotation_sha256": catalog.file_sha256(options["annotations_key"], path),
        "images": int(options[f"{spec.split}_images"]),
        "subsets": subsets,
    }


def protocol_entry(config: Config, root: Path) -> dict[str, Any]:
    """What the record says about one resolved profile (JSON-ready: lists, no tuples)."""
    catalog = Catalog(root)
    captioner = config.training.captioner
    recipe = section_view(to_dict(config), [captioner])[captioner]  # without the host keys
    entry = {
        "run": config.run_name,
        "source": config.source.name,
        "captioner": captioner,
        "precision": config.training.precision,
        "arms": list(config.training.methods),
        "seeds": list(config.training.seeds),
        "windows": config.training.windows,
        "budget_reference": BUDGET_REFERENCE,
        "recipe": {
            key: value for key, value in recipe.items() if key not in ("model", "retrieval")
        },
        "model": recipe.get("model", {}),  # the network (PCM-Net's recipe has none)
        "retrieval": recipe.get("retrieval", {}),
        "metrics": list(config.evaluation.metrics),
        "extended_metrics": config.evaluation.extended_metrics,
        "benchmarks": [
            benchmark_entry(root, name, catalog) for name in config.evaluation.benchmarks
        ],
        "method_sections": section_view(to_dict(config), METHOD_SECTIONS),
        "config_identity": config.identity,
    }
    return json.loads(json_dumps(entry))  # the form the file stores


def record_path(root: Path, profiles: Sequence[str]) -> Path:
    """The record the profiles train under: the file their ``[experiment] protocol`` names. The
    profiles of one record all name it; profiles of two records are written one record at a
    time."""
    named = {
        profile: resolve(root, load_project_config(profile, root).experiment.protocol).resolve()
        for profile in profiles
    }
    require(
        len(set(named.values())) == 1,
        "The profiles name different protocol records: "
        + ", ".join(f"{profile}: {path}" for profile, path in named.items()),
        repair="Write one record at a time, from the profiles whose [experiment] protocol names it",
    )
    return next(iter(named.values()))


def write_protocol(root: Path, profiles: Sequence[str], out: Path) -> dict[str, Any]:
    """The record of ``profiles`` (paths from the project root), written to ``out``, the record
    their ``[experiment] protocol`` names (``record_path``): stage 05 of a profile reads that file
    and no other. The code is committed: a record names the commit its profiles and the code are
    in, so a tracked file that differs from the last commit stops it, and so does a profile, a file
    of its ``extends`` chain or the dataset catalog that git does not track (other untracked files
    do not)."""
    changes = tracked_changes(root)
    require(
        changes is not None,
        f"{root} is not a git checkout: the record cannot name the commit it was written from",
        repair="Write the record in the repository clone",
    )
    require(
        not changes,
        f"Tracked files differ from the last commit: {changes[:8]}",
        repair="Commit them first (the record names the commit its profiles and the code are in), "
        "then write the record",
    )
    read = [path for profile in profiles for path in profile_files(root / profile)]
    missing = untracked(root, [*read, root / CATALOG])
    require(
        not missing,
        f"Files the record reads are not tracked by git: {missing}",
        repair="Commit the profiles (and the files they extend) and the dataset catalog first: "
        "the record names the commit they are in",
    )
    named = record_path(root, profiles)
    require(
        Path(out).resolve() == named,
        f"The profiles train under the record {named}, not {out}",
        repair="Write the record to the path the profiles' [experiment] protocol names (the "
        "default of tools/write_protocol.py), or change that key and commit it",
    )
    configs = [load_project_config(profile, root) for profile in profiles]
    require(
        len({config.experiment.study_id for config in configs}) == 1,
        "The profiles of one protocol record belong to one study",
        repair="Give every profile the same [experiment] study_id",
    )
    record = {
        "schema": SCHEMA,
        "study_id": configs[0].experiment.study_id,
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_identity": source_identity(root),
        "selection": {
            "metric": SELECTION_METRIC,
            "rule": RULE,
            "ties": "earliest window",
            "subsets": "read at the window of their benchmark",
            "metrics": "every metric at the CIDEr-chosen window",
            "seeds": "mean over seeds of the per-seed values",
            "validation_splits": "not used for any choice",
        },
        "checkpoints": CHECKPOINTS,
        "statement": STATEMENT,
        "profiles": {profile_key(config, root): protocol_entry(config, root) for config in configs},
    }
    write_json(out, record)
    return record


def require_protocol(ctx: RunContext) -> str | None:
    """The SHA-256 of the protocol record the profile and the arm are listed in, which stage 05
    writes into every ``job.json``; None for a smoke profile, which needs no record. A missing
    record, another study, an unlisted profile or arm, or a profile that differs from its entry
    in any field of ``CHECKED`` stops with ``IntegrityError``; another ``Config.identity`` or
    another source tree only warns."""
    config = ctx.config
    if config.experiment.smoke:
        return None
    path = ctx.path(config.experiment.protocol)
    require(path.is_file(), f"The protocol record {path} does not exist", repair=REPAIR)
    record = read_json(path)
    require(
        record.get("schema") == SCHEMA and record.get("study_id") == config.experiment.study_id,
        f"{path} is not a {SCHEMA} record of study {config.experiment.study_id!r} "
        f"(schema {record.get('schema')!r}, study {record.get('study_id')!r})",
        repair=REPAIR,
    )
    key = profile_key(config, ctx.root)
    require(
        key in record["profiles"],
        f"The profile {key} is not listed in the protocol record {path}",
        repair=REPAIR,
    )
    entry = record["profiles"][key]
    require(
        ctx.method in entry["arms"],
        f"The arm {ctx.method} is not listed for {key} in the protocol record {path}: "
        f"{entry['arms']}",
        repair=REPAIR,
    )
    current = protocol_entry(config, ctx.root)
    differing = [name for name in CHECKED if entry.get(name) != current[name]]
    require(
        not differing,
        f"The profile {key} differs from the protocol record {path} in {differing}",
        repair=REPAIR,
    )
    warn_if_differs(
        "protocol",
        entry.get("config_identity"),
        current["config_identity"],
        message=f"The configuration of {key} differs from the one the protocol record saw",
    )
    warn_if_differs(
        "code",
        record["source_identity"]["source_tree_sha256"],
        source_tree(ctx.root)["source_tree_sha256"],
        message=f"The code differs from the one the protocol record {path} was written from",
    )
    return sha256_file(path)
