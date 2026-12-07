"""The resolved configuration of every profile, with where each value comes from.

Every setting of a profile file the study trains (a source and a captioner), as the program resolved
it (``load_project_config``, then ``to_dict`` without the host keys of ``config.scopes``): a value
the profile file sets (or one of the files it extends) is ``profile``, any other is the ``config
default``. The values the run derived from the data (the reuse weight, the long-caption word count,
the optimizer steps, the class counts of the entity vocabularies) are ``derived``, read from the
records of the main arm and named in ``record``. No module of the package types a hyper-parameter.
"""

from __future__ import annotations

import json
from typing import Any

from ..config import to_dict
from ..config.loading import read_toml
from ..config.scopes import identity_sections, section_view
from ..context import load_project_config
from .outputs import BuildContext, Built, Row
from .paper_layout import MAIN
from .study import CaptionerEntry, Profile

CONFIG_DEFAULT, PROFILE, DERIVED = "config default", "profile", "derived"


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """The leaves of a section as (dotted key, value); a list is one JSON text."""
    if isinstance(value, dict):
        return [leaf for key, item in value.items() for leaf in _flatten(item, f"{prefix}{key}.")]
    if isinstance(value, (list, tuple)):
        return [(prefix.rstrip("."), json.dumps(value, sort_keys=True))]
    return [(prefix.rstrip("."), value)]


def _set_in_profile(raw: dict[str, Any], section: str, key: str) -> bool:
    """Whether the profile files set ``section.key`` (a dotted key reaches into a nested table;
    a table of values such as ``retrieval`` counts as set when it names the entry)."""
    node: Any = raw.get(section, {})
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _derived(ctx: BuildContext, profile: Profile, entry: CaptionerEntry) -> list[Row]:
    """The values of the main arm's records a table of hyper-parameters also prints."""
    if MAIN not in entry.arms:
        return []
    training = ctx.records.get(profile, "training_summary", captioner=entry.captioner, arm=MAIN)
    budget = training["budget"]
    summary = ctx.records.get(profile, "pairing_summary", arm=MAIN)
    # The entity vocabularies a captioner retrieves from at test time, by their class counts.
    banks = training.get("preparation", {}).get("banks", {})
    sources = {
        "reuse_weight": (summary["pairing"]["reuse_weight"], "04_pairing summary pairing"),
        "long_caption_min_words": (
            summary["pool"]["priority"]["long_caption_min_words"],
            "04_pairing summary pool.priority",
        ),
        "steps_per_window": (budget["steps_per_window"], "05_training summary budget"),
        "total_steps": (budget["total_steps"], "05_training summary budget"),
        "reference_pairs": (budget["reference_pairs"], "05_training summary budget"),
        "seed_count": (len(entry.seeds), "the profile's training seeds"),
        **{
            f"vocabulary_classes.{name}": (bank["classes"], "05_training summary preparation.banks")
            for name, bank in banks.items()
        },
    }
    return [
        {"section": "derived", "key": key, "value": value, "source": DERIVED, "record": record}
        for key, (value, record) in sources.items()
    ]


def hyperparameters(ctx: BuildContext) -> Built:
    rows: list[Row] = []
    root = ctx.study.root
    for profile, entry in ctx.fits():
        config = load_project_config(entry.profile, root)
        raw = read_toml(root / entry.profile)
        resolved = to_dict(config)
        key = {"profile": profile.source, "captioner": entry.captioner}
        for section, values in section_view(resolved, identity_sections(resolved)).items():
            for leaf, value in _flatten(values):
                source = PROFILE if _set_in_profile(raw, section, leaf) else CONFIG_DEFAULT
                rows.append(
                    key
                    | {"section": section, "key": leaf, "value": value, "source": source}
                    | {"record": None}
                )
        rows += [key | row for row in _derived(ctx, profile, entry)]
    return Built({"hyperparameters": rows})
