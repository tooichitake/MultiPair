"""The Q-Judger session of stage 07: one engine rates the distinct (caption row, picture) pairs of
every audited arm's panel once, and the ratings are kept where every arm's summary reads them.

The ratings belong to a pair, not to an arm: they are kept once per source in ``07_audit/judge``
(``records``, keyed by ``pair_key``, with the settings they were made with in ``identity.json``).
A pair that two arms hold is rated once, which also keeps one pair from being rated twice, as
identical pairs rated twice differ in the rating by 20 points or more in over half of the cases.
A pair that already has a rating (an interrupted audit continued with ``--resume``) is not asked
again.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..audit.panel import PanelItem, distinct_pairs
from ..context import RunContext
from ..utils.integrity import warn_if_differs
from ..utils.io import ShardedRecordWriter, read_json, read_records, write_json
from . import layout


def record_identity(directory: Path, identity: dict) -> None:
    """The settings the ratings of the source's record directory were made with. A start with
    other settings is warned about (the records are kept, never rewritten), so ratings of two
    settings are not mixed unnoticed."""
    path = directory / "identity.json"
    if path.is_file():
        warn_if_differs(
            "audit_identity",
            read_json(path),
            identity,
            message=f"{directory.name} records were made with other settings than this start's",
            directory=str(directory),
        )
    else:
        write_json(path, identity)


def rate_pairs(ctx: RunContext, items: Iterable[PanelItem]) -> dict[str, dict]:
    """Q-Judger ratings of the distinct pairs of ``items`` that have none yet, from one engine
    session (none is started when every pair is rated); returns the stored verdict of every pair
    of the source, by ``pair_key``."""
    from ..audit.judges import QJUDGER, parse_judgment
    from ..audit.qjudger import PROMPT_FILES_SHA256
    from ..vlm.engine import VLMEngine

    config = ctx.config.audit
    rows = [
        {"key": pair.key, "caption": pair.caption, "image_path": str(ctx.path(pair.image_path))}
        for pair in distinct_pairs(items)
    ]
    output = layout.judge_dir(ctx)
    record_identity(
        output,
        {
            "judge": QJUDGER.name,
            "model": [QJUDGER.model_id, QJUDGER.revision],
            "options": config.judge_options,
            "prompts_sha256": PROMPT_FILES_SHA256,
        },
    )
    done = {record["key"] for record in read_records(output / "records")}
    todo = [row for row in rows if row["key"] not in done]
    if todo:
        with (
            VLMEngine.for_audit(
                ctx.root,
                config,
                output / "engine",
                cache_directory=ctx.config.models.cache_directory,
                watchdog=ctx.watchdog,
            ) as engine,
            ShardedRecordWriter(
                output / "records", rows_per_shard=config.engine.batch_rows
            ) as writer,
        ):
            contract = engine.judge_contract  # resolved once, by the engine
            for start in range(0, len(todo), config.engine.batch_rows):
                block = todo[start : start + config.engine.batch_rows]
                for row, result in zip(block, engine.judge(block), strict=True):
                    parsed = parse_judgment(
                        contract, result["raw"], truncated=result.get("finish_reason") == "length"
                    )
                    writer.append({**row, **result, "parsed": parsed})
                writer.flush()
    return {record["key"]: record for record in read_records(output / "records")}
