"""In-process judge backend with the worker's result format (no vLLM, no GPU)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from caption_curation.audit.qjudger import qjudger_level3_to_level2


def unit_hash(*parts: str) -> float:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") + 0.5) / 2**64


def alignment_verdict(row: Mapping[str, Any]) -> str:
    """A schema-valid Q-Judger Alignment answer for a judge row: every facet of every group of
    the checklist scored 0, 1, 2 or N/A by a hash of the row key and the facet (so the same pair
    always gets the same rating, whichever arm asks, and different pairs get different ones)."""
    groups: dict[str, dict] = {}
    for facet, group in qjudger_level3_to_level2("Alignment").items():
        unit = unit_hash(str(row["key"]), facet)
        score = "N/A" if unit < 0.1 else 0 if unit < 0.3 else 1 if unit < 0.6 else 2
        groups.setdefault(group, {})[facet] = {"score": score}
    return json.dumps(groups)
