"""The Q-Judger protocol: prompt files, checklist, answer schema and the answer parser.

Q-Judger: Qwen-Image-Bench (https://github.com/QwenLM/Qwen-Image-Bench, Apache License 2.0, commit
8ab1fb47df2fba7b0cb046770a87f6323b98ecfc). The system prompt, user prompt template, checklists,
0/1/2 -> 0/60/100 score map and level-3 to level-2 grouping are copied from its checklists.py and
score_utils.py; extraction and aggregation follow its score_utils.py.

The prompts live in ``audit/prompts/*.txt`` (byte-identical to the recorded prompt strings; the
tests compare their digests). This module uses the standard library only: the vLLM worker imports
it (through ``audit.judges``) before vLLM starts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

PROMPT_DIRECTORY = Path(__file__).resolve().parent / "prompts"
# The identity of the shared rating records (``judge/identity.json``): the SHA-256 of the prompt
# files the stored ratings were made with, which included the checklists of four dimensions this
# project does not rate. The value cannot be recomputed from the files of the tree; the prompts in
# use are pinned by ``prompt_sha256`` of the contract
# (``tests/unit/audit/test_judges.py``).
PROMPT_FILES_SHA256 = "a973ca8652be8f8638087694f85bed327df5bc988c93d82f2ddc5262718c3e90"


@cache
def prompt_text(name: str) -> str:
    """A prompt file of ``audit/prompts`` without the final newline the file ends with."""
    return (PROMPT_DIRECTORY / f"{name}.txt").read_text(encoding="utf-8").removesuffix("\n")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


SCORE_MAP = {0: 0.0, 1: 60.0, 2: 100.0}
QJ_DIMENSIONS = ("Alignment",)  # the one dimension this project rates (of upstream's five)
QJ_DEFAULT_DIMENSION = QJ_DIMENSIONS[0]


def qjudger_checklist(dimension: str) -> str:
    return prompt_text(f"qjudger_checklist_{_slug(dimension)}")


@cache
def qjudger_level3_to_level2(dimension: str) -> dict[str, str]:
    """Level-3 facet -> level-2 group, read from the checklist (``## group`` then ``- facet: ...``).

    This is the upstream ``LEVEL3_TO_LEVEL2`` table; it is derived from the checklist text so the
    two can never disagree.
    """
    mapping: dict[str, str] = {}
    group = ""
    for line in qjudger_checklist(dimension).splitlines():
        if line.startswith("## "):
            group = line[3:].strip()
        elif line.startswith("- "):
            facet = line[2:].split(":", 1)[0].strip()
            mapping[facet] = group
    return mapping


def qjudger_answer_schema(dimension: str) -> dict:
    """JSON schema of the answer the user prompt asks for: every level-2 group of the checklist
    with every level-3 facet under its checklist name, each ``{"score": 0 | 1 | 2 | "N/A"}``.
    This forces facet-level answers (the free answer sometimes stops at the group level)."""
    score = {
        "type": "object",
        "properties": {"score": {"enum": [0, 1, 2, "N/A"]}},
        "required": ["score"],
        "additionalProperties": False,
    }
    groups: dict[str, dict] = {}
    for facet, group in qjudger_level3_to_level2(dimension).items():
        groups.setdefault(group, {})[facet] = score
    properties = {
        group: {
            "type": "object",
            "properties": facets,
            "required": list(facets),
            "additionalProperties": False,
        }
        for group, facets in groups.items()
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def qjudger_system_prompt() -> str:
    return prompt_text("qjudger_system")


def qjudger_user_template() -> str:
    return prompt_text("qjudger_user")


# --------------------------------------------------------------------------------------------------
# Answer parser
# --------------------------------------------------------------------------------------------------


def _mean(values: Iterable[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def _close_brackets(text: str, limit: int = 3) -> str | None:
    """Append at most ``limit`` missing closers to a verdict complete but for its final brackets.

    Returns None when the text needs anything else.
    """
    stack, in_string, escaped = [], False, False
    for char in text:
        if in_string:
            escaped = char == "\\" and not escaped
            if char == '"' and not escaped:
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]" and (not stack or stack.pop() != char):
            return None
    if stack and not in_string and len(stack) <= limit:
        return text + "".join(reversed(stack))
    return None


def _json_after_thinking(text: str) -> tuple[Any, bool]:
    """(verdict, repaired): the JSON object after the thinking section.

    Follows upstream ``extract_json_from_response``, plus a conservative repair of a verdict that
    only lacks its final closing brackets; ``repaired`` marks that case.
    """
    end = text.rfind("</think>")
    text = (text[end + len("</think>") :] if end != -1 else text).strip()
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group()), False
        except json.JSONDecodeError:
            closed = _close_brackets(match.group())
            if closed is not None:
                try:
                    return json.loads(closed), True
                except json.JSONDecodeError:
                    pass
    return None, False


def _map_score(raw: object) -> float | None:
    if isinstance(raw, str) and raw.upper() == "N/A":
        return None
    try:
        return SCORE_MAP[int(raw)]
    except (KeyError, ValueError, TypeError):
        return None


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def checklist_name(name: str, dimension: str) -> str:
    """The checklist spelling of a facet or group name the judge wrote with other separators
    ("Material_Properties", "Difference_Similarity"); other names are kept."""
    mapping = qjudger_level3_to_level2(dimension)
    names = {_name_key(known): known for known in (*mapping, *mapping.values())}
    return names.get(_name_key(name), name)


def _regroup(parsed: dict, dimension: str) -> dict:
    """Upstream ``fix_score_json``: flat or misplaced facets go under their level-2 group.

    Names written with other separators take their checklist spelling (parser r12-3).
    """
    mapping = qjudger_level3_to_level2(dimension)

    def canonical(name: str) -> str:
        return checklist_name(name, dimension)

    first = next(iter(parsed.values()), None)
    if isinstance(first, dict) and "score" in first:
        pairs = [(canonical(name), canonical(name), value) for name, value in parsed.items()]
    else:
        pairs = [
            (canonical(name), canonical(level2), value)
            for level2, facets in parsed.items()
            if isinstance(facets, dict)
            for name, value in facets.items()
        ]
    result: dict = {}
    for name, default, value in pairs:
        result.setdefault(mapping.get(name, default), {})[name] = value
    return result


def parse_qjudger_judgment(raw: str | None, dimension: str, *, truncated: bool = False) -> dict:
    """Preserve complete evidence; malformed or truncated responses are not zero scores.

    ``input_token_ids`` and ``output_token_ids`` stay in every verdict as null (the record
    schema); the token counts are recorded with the engine output instead.
    """
    evidence = {
        "raw": raw,
        "input_token_ids": None,
        "output_token_ids": None,
        "output_truncated": bool(truncated),
    }
    try:
        if truncated or not isinstance(raw, str):
            raise ValueError(
                "Q-Judger response reached its token ceiling without a complete verdict"
            )
        parsed, repaired = _json_after_thinking(raw)
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("Q-Judger output has no JSON verdict")
        # The model often wraps the whole verdict in the dimension key; upstream only coped with a
        # flat body under it.
        wrapped = (
            list(parsed) == [dimension]
            and isinstance(parsed[dimension], dict)
            and parsed[dimension]
        )
        body = parsed[dimension] if wrapped else parsed
        facets, level2 = {}, {}
        for group, items in _regroup(body, dimension).items():
            mapped = {
                name: _map_score(item.get("score") if isinstance(item, dict) else item)
                for name, item in items.items()
            }
            facets.update(mapped)
            level2[group] = _mean(list(mapped.values()))
        score = _mean(list(level2.values()))
        if score is None:
            raise ValueError("Q-Judger marked every facet not applicable")
        applicable = [value for value in facets.values() if value is not None]
        rating = {
            "overall": float(score),
            "uncertain": False,
            "facets_scored": len(applicable),
            "facet_pass_fraction": sum(value >= SCORE_MAP[1] for value in applicable)
            / len(applicable),
        }
        return {
            **evidence,
            "status": "rated",
            "repaired": repaired,
            "rating": rating,
            "parsed": parsed,
            "facets": facets,
            "level2_scores": level2,
            "reward": float(score) / 100,
            "derived_alignment_scope": (
                "Facet pass fraction is the share of applicable facets scored 1 or 2; not "
                "calibrated correctness or human truth"
            ),
        }
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return {
            **evidence,
            "status": "invalid_response",
            "rating": None,
            "parsed": None,
            "reward": None,
            "error": str(error),
        }
