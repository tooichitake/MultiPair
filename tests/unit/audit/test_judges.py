"""The ported Q-Judger adapter keeps the r12-r17 prompts, contract and parser behavior."""

from __future__ import annotations

import pytest

from caption_curation.audit import judges, qjudger

# Prompt digest of the r12-r17 adapter, recorded when the adapter was ported (the r17 code tree
# itself is no longer kept).
ALIGNMENT_DIGEST = "1ce8a3939766bd3ed7acc9d64d6d8a0e11136d077051aff13b7d90b7ebfe131f"


def test_the_qjudger_prompt_is_byte_identical() -> None:
    contract = judges.judge_contract()
    assert contract["options"]["dimension"] == "Alignment"
    assert contract["prompt_sha256"] == ALIGNMENT_DIGEST


def test_only_the_alignment_dimension_is_rated() -> None:
    with pytest.raises(ValueError, match="dimension must be one of"):
        judges.judge_contract({"dimension": "Quality"})


def test_only_qjudger_is_registered() -> None:
    contract = judges.judge_contract()
    assert contract["model_id"] == "flukethoughts/Qwen-Image-Bench-NVFP4"
    assert contract["revision"] == "469307aa083980e80c03c3f6778ed2fc5d07025e"


def test_level3_mapping_from_the_checklist() -> None:
    mapping = qjudger.qjudger_level3_to_level2("Alignment")
    assert mapping["Quantity"] == "Attributes"
    assert mapping["2D Space"] == "Layout"
    assert mapping["Real-world Scene"] == "Scene"
    assert len(mapping) == 16


def test_messages_sampling_and_parsing() -> None:
    contract = judges.judge_contract({"max_new_tokens": 8192})
    system, before, after = judges.judge_messages(contract, "a dog on a sofa")
    assert system.startswith("You are an expert evaluator")
    assert before.endswith("# Generated Image\n") and "a dog on a sofa" in before
    assert after.startswith("\n\n# Evaluation Dimension\nAlignment")
    assert judges.judge_sampling(contract) == {
        "temperature": 0.0,
        "max_tokens": 8192,
        "top_k": 1,
        "top_p": 1.0,
        "repetition_penalty": 1.05,
        "seed": 42,
    }
    raw = (
        '<think>x</think>{"Alignment": {"Attributes": {"Quantity": {"score": 2}, '
        '"Color": {"score": "N/A"}}, "Scene": {"Real-world Scene": {"score": 0}}}}'
    )
    verdict = judges.parse_judgment(contract, raw)
    assert verdict["status"] == "rated"
    assert verdict["rating"]["overall"] == pytest.approx(50.0)
    assert verdict["facets"] == {"Quantity": 100.0, "Color": None, "Real-world Scene": 0.0}
    assert verdict["input_token_ids"] is None and verdict["output_token_ids"] is None
    assert judges.parse_judgment(contract, raw, truncated=True)["status"] == "invalid_response"
    repaired = judges.parse_judgment(contract, '{"Attributes": {"Quantity": {"score": 1}')
    assert repaired["status"] == "rated" and repaired["repaired"]


@pytest.mark.parametrize(
    "options",
    [{"seed": True}, {"top_k": 1.5}, {"min_pixels": 5}, {"bogus": 1}, {"max_new_tokens": 0}],
)
def test_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError):
        judges.judge_contract(options)


def test_the_budget_and_the_constrained_answer_are_off_unless_asked() -> None:
    plain = judges.judge_contract({})
    assert plain["options"]["thinking_token_budget"] is None
    assert plain["options"]["constrained_json"] is False
    assert "json_schema" not in judges.judge_sampling(plain)
    assert "thinking_token_budget" not in judges.judge_sampling(plain)
    asked = judges.judge_contract({"thinking_token_budget": 6000, "constrained_json": True})
    sampling = judges.judge_sampling(asked)
    assert sampling["thinking_token_budget"] == 6000
    schema = sampling["json_schema"]
    assert list(schema["properties"]) == ["Attributes", "Actions", "Layout", "Relations", "Scene"]
    scene = schema["properties"]["Scene"]
    assert scene["required"] == ["Real-world Scene", "Virtual Scene"]
    assert scene["properties"]["Virtual Scene"]["properties"]["score"]["enum"] == [0, 1, 2, "N/A"]
    assert sum(len(group["properties"]) for group in schema["properties"].values()) == 16
    with pytest.raises(ValueError, match="thinking_token_budget"):
        judges.judge_contract({"thinking_token_budget": 1.5})


def test_the_constrained_answer_parses_like_a_free_one() -> None:
    contract = judges.judge_contract({})
    raw = (
        '{"Attributes": {"Quantity": {"score": 2}, "Facial Expression": {"score": "N/A"}}, '
        '"Scene": {"Real-world Scene": {"score": 1}, "Virtual Scene": {"score": "N/A"}}}'
    )
    verdict = judges.parse_judgment(contract, raw)
    assert verdict["status"] == "rated"
    assert verdict["level2_scores"] == {"Attributes": 100.0, "Scene": 60.0}
