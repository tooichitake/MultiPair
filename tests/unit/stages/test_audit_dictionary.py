"""The data dictionary of stage 07 (audit) describes what the stage writes.

The test produces the real files of the stage with the real writers (fakes only for the models and
the metric tools that need Java or a GPU) and compares the tree with the dictionary (see
``fakes.dictionaries``).
"""

from __future__ import annotations

from pathlib import Path

from caption_curation.context import RunContext
from caption_curation.stages import audit
from caption_curation.stages.dictionaries import (
    AUDIT_DICTIONARY,
)
from caption_curation.utils.io import read_json, read_jsonl
from fakes.audit_project import ARM as AUDIT_ARM
from fakes.audit_project import build_audit_project, patch_judge
from fakes.dictionaries import (
    DICTIONARY,
    check_fields,
    check_files,
    check_sections,
)

OFFICIAL = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE")

# --------------------------------------------------------------------------------------------------
# Stage 07: the audit of the source's arms
# --------------------------------------------------------------------------------------------------

VERDICT = '{"Attributes": {"Quantity": {"score": 2}}, "Scene": {"Setting": {"score": 1}}}'


def audit_ctx(root: Path, monkeypatch) -> RunContext:
    """The audit of a render arm over the twelve-caption audit project (tests/fakes/audit_project):
    SynC's pairs as the control, the arm's pairs with renders from a render bank, a real judge
    parser behind a fake engine."""
    config = build_audit_project(root)
    patch_judge(
        monkeypatch,
        judge_fn=lambda row: "no verdict" if int(row["key"].split(":")[1]) % 2 else VERDICT,
        real_parser=True,
    )
    return RunContext(root, config, "audit")


def test_the_audit_dictionary_describes_the_files_of_an_arm(tmp_path, monkeypatch):
    ctx = audit_ctx(tmp_path, monkeypatch)
    summary = audit.run(ctx)[AUDIT_ARM]
    assert summary["human"]["exported"] > 0 and summary["judge"]["distinct_pairs"] > 0
    directory = ctx.output / AUDIT_ARM

    assert read_json(directory / DICTIONARY) == AUDIT_DICTIONARY
    matches = check_files(
        directory,
        AUDIT_DICTIONARY,
        unverified=("../judge/engine/",),  # only a real engine writes its session files
    )
    assert matches["human/images/<item>"] and matches["../judge/records/part-<NNNNNN>.jsonl"]
    checked = check_sections(
        directory,
        AUDIT_DICTIONARY,
        matches,
        exhaustive=(
            "summary.json",
            "diversity.json",
            "key/key.json",
            "human/panel.csv",
            "../judge/identity.json",
        ),
    )
    assert checked >= 7
    judged = read_json(directory / "judge.json")
    check_fields(judged, AUDIT_DICTIONARY["judge.json"], "judge.json", exhaustive=True)
    method = judged["methods"][AUDIT_ARM]
    check_fields(
        method, AUDIT_DICTIONARY["judge.json by method"], "judge by method", exhaustive=True
    )
    assert set(method["overall"]) == {"mean", "ci_low", "ci_high"}
    diversity = read_json(directory / "diversity.json")
    for block in (diversity["arm"], diversity["control"]):
        check_fields(
            block, AUDIT_DICTIONARY["diversity.json block"], "diversity block", exhaustive=True
        )
    panel = read_json(directory / "panel.json")
    assert set(panel) == {"sample", "own", "other", "render", "render_own"}
    for stratum in panel.values():
        check_fields(
            stratum,
            {"methods, caption_rows, arm_pairs, control_pairs": ""},
            "panel stratum",
            exhaustive=True,
        )
    key = read_json(directory / "key/key.json")
    item_fields = "item, image, pair_key, caption_row, caption, image_path, is_render, methods"
    item_fields += ", roles, strata, keys, methods_by_stratum"
    check_fields(key["items"][0], {item_fields: ""}, "key item", exhaustive=True)
    # both verdict shapes: rated and invalid
    records = list(
        read_jsonl(
            next(iter((ctx.stage_directory("audit") / "judge/records").glob("part-*.jsonl")))
        )
    )
    assert {record["parsed"]["status"] for record in records} == {"rated", "invalid_response"}
    parsed = AUDIT_DICTIONARY["../judge/records parsed"]
    for record in records:
        check_fields(record["parsed"], parsed, "parsed verdict")
    rated = next(r["parsed"] for r in records if r["parsed"]["status"] == "rated")
    check_fields(set(rated) | {"error"}, parsed, "parsed verdict", exhaustive=True)
