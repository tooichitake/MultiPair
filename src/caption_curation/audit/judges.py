"""The post-hoc judge: Q-Judger.

The judge never feeds assignment, calibration, regeneration or checkpoint selection. It has its
own prompt, parser, default decoding, pinned checkpoint and options. ``[audit] judge_options`` may
override any decoding or processing option. The resolved contract, including every option and the
prompt digest, is recorded with every judgment. Only the validity of values is checked.

The Q-Judger prompts and answer parser are in ``audit/qjudger.py`` (default checkpoint: the NVFP4
build ``flukethoughts/Qwen-Image-Bench-NVFP4`` of ``Qwen/Qwen-Image-Bench``, Apache-2.0). This
module uses the standard library only: the vLLM worker imports it before vLLM starts.
"""

from __future__ import annotations

from hashlib import sha256
from typing import ClassVar

from .qjudger import (
    QJ_DEFAULT_DIMENSION,
    QJ_DIMENSIONS,
    parse_qjudger_judgment,
    qjudger_answer_schema,
    qjudger_checklist,
    qjudger_system_prompt,
    qjudger_user_template,
)

_OPTION_TYPES = {
    "max_new_tokens": int,
    "temperature": float,
    "top_k": int,
    "top_p": float,
    "repetition_penalty": float,
    "seed": int,
    "enable_thinking": bool,
    "min_pixels": int,
    "max_pixels": int,
    "dimension": str,
    "thinking_token_budget": int,
    "constrained_json": bool,
}


def _valid_option(value: object, kind: type) -> bool:
    if kind is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    return isinstance(value, kind) or (kind is float and isinstance(value, int))


# The parser revision is recorded with every judgment (an identity string, never renamed). "r12-3"
# is the upstream ``fix_score_json`` plus the unwrapping of the dimension wrapper, the repair of
# missing closing brackets and the reading of facet names written with other separators
# ("Material_Properties") as their checklist names, so that they join their level-2 group.
QJ_PARSER_REVISION = "r12-3"


class QJudger:
    """The Q-Judger adapter: prompt, parser, default checkpoint and default options."""

    name = "qjudger"
    parser_revision = QJ_PARSER_REVISION
    model_id = "flukethoughts/Qwen-Image-Bench-NVFP4"
    revision = "469307aa083980e80c03c3f6778ed2fc5d07025e"
    base_model = "Qwen/Qwen-Image-Bench"
    code_revision = "8ab1fb47df2fba7b0cb046770a87f6323b98ecfc"
    weights_license = "Apache-2.0 (inherited from Qwen/Qwen-Image-Bench)"
    overall_scale = (
        "Q-Judger level-1 score of the chosen dimension, 0 to 100 (0 fail, 60 pass, 100 excellent)"
    )
    defaults: ClassVar[dict] = {
        "dimension": QJ_DEFAULT_DIMENSION,
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repetition_penalty": 1.05,
        "seed": 42,
        "enable_thinking": True,
        "min_pixels": None,
        "max_pixels": None,
        # Both are off here and switched on by ``[audit] judge_options`` (config/run.py; they need
        # ``[audit.engine] reasoning_parser = "qwen3"``): a cap on the reasoning tokens after which
        # vLLM forces the end of the thinking, and a JSON schema for the answer that applies only
        # after the reasoning.
        "thinking_token_budget": None,
        "constrained_json": False,
    }

    def options(self, overrides: dict | None) -> dict:
        overrides = dict(overrides or {})
        unknown = set(overrides) - set(self.defaults)
        if unknown:
            raise ValueError(f"Unknown {self.name} judge option(s): {sorted(unknown)}")
        merged = {**self.defaults, **overrides}
        for key, value in merged.items():
            if value is None:
                continue
            kind = _OPTION_TYPES[key]
            if not _valid_option(value, kind):
                raise ValueError(f"{self.name} judge option {key} must be {kind.__name__}")
        if merged["max_new_tokens"] < 1:
            raise ValueError("max_new_tokens must be positive")
        low, high = merged["min_pixels"], merged["max_pixels"]
        if (low is None) != (high is None) or (low is not None and not 0 < low <= high):
            raise ValueError("min_pixels and max_pixels must be given together with 0 < min <= max")
        if merged["dimension"] not in QJ_DIMENSIONS:
            raise ValueError(f"Q-Judger dimension must be one of {sorted(QJ_DIMENSIONS)}")
        return merged

    def messages(self, caption: str, options: dict) -> tuple[str, str, str]:
        user = qjudger_user_template().format(
            prompt=caption,
            level1_dim=options["dimension"],
            format_checklist=qjudger_checklist(options["dimension"]),
        )
        before, after = user.split("<image>", 1)
        return qjudger_system_prompt(), before, after

    def prompt_digest(self, options: dict) -> str:
        text = (
            qjudger_system_prompt()
            + qjudger_user_template()
            + qjudger_checklist(options["dimension"])
        )
        return sha256(text.encode()).hexdigest()

    def parse(self, raw: str | None, options: dict, *, truncated: bool) -> dict:
        return parse_qjudger_judgment(raw, options["dimension"], truncated=truncated)


QJUDGER = QJudger()


def judge_contract(judge_options: dict | None = None) -> dict:
    """Resolve ``[audit] judge_options`` into the full judge contract recorded with every
    judgment."""
    judge = QJUDGER
    options = judge.options(judge_options)
    return {
        "judge": judge.name,
        "model_id": judge.model_id,
        "revision": judge.revision,
        "base_model": judge.base_model,
        "official_code_revision": judge.code_revision,
        "weights_license": judge.weights_license,
        "options": options,
        "prompt_sha256": judge.prompt_digest(options),
        "parser_revision": judge.parser_revision,
        "overall_scale": judge.overall_scale,
        "scope": (
            "Post-hoc proxy only; never used by assignment, calibration, regeneration or "
            "checkpoint selection"
        ),
    }


def judge_messages(contract: dict, caption: str) -> tuple[str, str, str]:
    """(system prompt, text before the image, text after the image); an empty part is omitted."""
    return QJUDGER.messages(caption, contract["options"])


def judge_sampling(contract: dict) -> dict:
    """Decoding options of a contract as vLLM ``SamplingParams`` keyword arguments.

    ``max_new_tokens`` becomes ``max_tokens``; unset (None) options keep the vLLM default, exactly
    as the recorded judgments were sampled.
    """
    options = contract["options"]
    sampling = {"temperature": options["temperature"], "max_tokens": options["max_new_tokens"]}
    for key in ("top_k", "top_p", "repetition_penalty", "seed", "thinking_token_budget"):
        if options.get(key) is not None:
            sampling[key] = options[key]
    if options.get("constrained_json"):
        sampling["json_schema"] = qjudger_answer_schema(options["dimension"])
    return sampling


def parse_judgment(contract: dict, raw: str | None, *, truncated: bool = False) -> dict:
    return QJUDGER.parse(raw, contract["options"], truncated=truncated)
