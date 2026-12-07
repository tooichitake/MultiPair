"""Slot ledger of a generation job: reservations and outcomes (requests, seeds and image
identities are in ``request``).

A *slot* is one generator attempt for one request. A slot is reserved durably (an ``issued``
record, one shard per batch) before the forward call that may produce it; its ``outcome`` record is
written after the JPEG is published. Every issued slot consumes budget: failed and uncertain slots
stay charged and are never retried silently. On restart an issued slot without an outcome is
completed when its JPEG exists and decodes as RGB at the frozen size, otherwise it is recorded as
failed (uncertain).

Records of ``out_dir``::

    job.json                      settings, pixel execution and request digest (first invocation)
    records/issued-*.jsonl        slot reservations
    records/outcome-*.jsonl       complete / failed outcomes
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils import env
from ..utils.integrity import require, sha256_bytes
from ..utils.io import ShardedRecordWriter, read_records
from .recipes import GenerationSettings
from .request import (
    GenerationRequest,
    attempt_seed,
    image_identity,
    source_namespace,
    templated_prompt_length,
)

logger = logging.getLogger(__name__)

OUTCOME_ROWS_PER_SHARD = 512
BUDGET_POLICY = "Every issued slot is charged, including failed and uncertain slots"


# --------------------------------------------------------------------------------------------------
# Stored pictures
# --------------------------------------------------------------------------------------------------


def read_valid_jpeg(path: Path, size: tuple[int, int]) -> tuple[bytes | None, str]:
    """(bytes, "") when ``path`` decodes as an RGB image of ``size``; else (None, reason)."""
    from PIL import Image

    if not path.is_file():
        return None, "no image file"
    data = path.read_bytes()
    try:
        with Image.open(io.BytesIO(data)) as persisted:
            persisted.load()
            if persisted.mode != "RGB" or persisted.size != size:
                return None, f"image is {persisted.mode} {persisted.size}, expected RGB {size}"
    except Exception as error:  # any decoder failure means the file is not a valid image
        return None, f"image does not decode: {error}"
    return data, ""


# --------------------------------------------------------------------------------------------------
# Outcome of a call
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationOutcome:
    """What a call left on disk.

    ``rows`` holds one row per issued slot with an outcome, in request order then retry order:
    the issued record merged with its outcome record (``status`` is complete or failed;
    ``uncertain`` marks a slot that was issued without an outcome and without a valid image).
    """

    rows: tuple[dict[str, Any], ...]
    counts: dict[str, Any]
    exhausted_caption_ids: tuple[str, ...] = ()

    @property
    def images(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if row["status"] == "complete"]

    @property
    def issued(self) -> int:  # charged slots
        return self.counts["issued"]

    @property
    def completed(self) -> int:
        return self.counts["complete"]

    @property
    def failed(self) -> int:
        return self.counts["failed"]

    @property
    def uncertain(self) -> int:
        return self.counts["uncertain"]

    @property
    def pending(self) -> int:  # requests (selective) or captions (initial) still owed an attempt
        return self.counts["pending"]


# --------------------------------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------------------------------


class SlotLedger:
    """Issued slots and their outcomes for one job directory (owned by the calling thread)."""

    def __init__(
        self,
        out_dir: Path,
        requests: tuple[GenerationRequest, ...],
        *,
        settings: GenerationSettings,
        pixel_execution: dict | None,
        root: Path,
        stop_on_exhaustion: bool = False,
    ) -> None:
        self.out_dir, self.root = out_dir, root
        self.requests, self.n = requests, len(requests)
        self.settings, self.pixel_execution = settings, pixel_execution
        self.attempts = settings.max_attempts_per_caption
        # A generated pool needs a picture of every caption, so the pool job asks to stop after
        # the first partition with an exhausted caption; any other job draws on.
        self.stop_on_exhaustion = stop_on_exhaustion
        self.size = (settings.width, settings.height)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        records = out_dir / "records"
        self.issued: dict[int, dict] = {}
        self.outcomes: dict[int, dict] = {}
        self.tries = [0] * self.n
        self.successful: set[int] = set()
        self.reissue: set[int] = set()  # issued before a kill, nothing published: drawn again
        for row in read_records(records, "issued"):
            self._check_issued(row)
            self.issued[row["slot"]] = row
            self.tries[row["request_index"]] += 1
        for row in read_records(records, "outcome"):
            require(
                row["slot"] in self.issued and row["slot"] not in self.outcomes,
                f"{records} has an outcome for slot {row['slot']} that was never issued (or two)",
                repair="Restore the original records directory or start a new output directory",
            )
            self._accept(row)
        self._issued_writer = ShardedRecordWriter(records, prefix="issued")
        self._outcome_writer = ShardedRecordWriter(
            records, prefix="outcome", rows_per_shard=OUTCOME_ROWS_PER_SHARD
        )

    # ---- slots -----------------------------------------------------------------------------------

    def slot_of(self, index: int, retry: int) -> int:
        return retry * self.n + index

    def path_of(self, row: dict) -> Path:
        return env.resolve(self.root, row["path"])

    def _check_issued(self, row: dict) -> None:
        index, retry = row.get("request_index"), row.get("retry")
        valid = (
            type(index) is int
            and type(retry) is int
            and 0 <= index < self.n
            and 0 <= retry < self.attempts
            and row.get("slot") == self.slot_of(index, retry)
            and row["slot"] not in self.issued
        )
        require(
            valid and row.get("key") == self.requests[index].key,
            f"Issued slot {row.get('slot')} of {self.out_dir} does not match the requests "
            f"(key {row.get('key')!r})",
            repair="Rerun with the original requests or use a new output directory",
        )

    def batches(self, batch_size: int) -> Iterator[tuple[list[int], int]]:
        """(request indices, retry) of each batch still owed, in the fixed partition order.

        Evaluated lazily: an initial-policy retry depends on the outcomes of the batch before it.
        """
        for start in range(0, self.n, batch_size):
            partition = range(start, min(self.n, start + batch_size))
            for retry in range(self.attempts):
                todo = [
                    index
                    for index in partition
                    if index not in self.successful
                    and (
                        self.slot_of(index, retry) not in self.issued
                        or self.slot_of(index, retry) in self.reissue
                    )
                ]
                if todo:
                    yield todo, retry
            if self.stop_on_exhaustion and any(i not in self.successful for i in partition):
                return  # an exhausted caption stops the pool (exact IDs reported)

    def _new_slot(self, index: int, retry: int, tokenizer: Any) -> dict:
        request, settings = self.requests[index], self.settings
        attempt_index = request.attempt + retry
        seed = attempt_seed(
            request.caption_id,
            request.caption,
            phase=settings.attempt_policy,
            base_seed=settings.base_seed,
            model_revision=settings.model_revision,
            attempt_index=attempt_index,
        )
        image_id, content_key = image_identity(
            request, settings, attempt_index=attempt_index, pixel_execution=self.pixel_execution
        )
        slot = self.slot_of(index, retry)
        path = self.out_dir / "images" / f"{slot:08d}-{image_id.split(':')[1][:16]}.jpg"
        row = {
            "slot": slot,
            "key": request.key,
            "caption_id": request.caption_id,
            "request_index": index,
            "retry": retry,
            "attempt_index": attempt_index,
            "seed": seed,
            "prompt": request.prompt,
            "caption": request.caption,
            "reference": "",  # always empty (generation draws from text); kept in every slot record
            "reference_sha256": "",
            "image_id": image_id,
            "source_namespace": source_namespace(settings),
            "source_key": content_key,
            "source_version": settings.model_revision,
            "path": env.relative_to_root(self.root, path),
            "issued_unix": time.time(),
        }
        if tokenizer is not None:
            # Prompt length against the tokenizer's own limit (SD1.4: CLIP's 77 tokens; FLUX pads
            # and truncates to max_sequence_length instead).
            ids = tokenizer(request.prompt, truncation=False)["input_ids"]
            row["prompt_tokens"] = len(ids)
            row["tokenizer_max_tokens"] = int(tokenizer.model_max_length)
            if settings.backend == "flux2klein":
                row.update(templated_prompt_length(tokenizer, request.prompt, settings))
        return row

    def reserve(self, indices: list[int], retry: int, tokenizer: Any = None) -> list[dict]:
        """Reserve one batch durably (one shard) before its forward call is issued; returns the
        slot rows in request order."""
        rows, fresh = [], []
        for index in indices:
            slot = self.slot_of(index, retry)
            if slot in self.reissue:  # the slot of the killed run, same seed, path and image id
                self.reissue.discard(slot)
                rows.append(self.issued[slot])
                continue
            row = self._new_slot(index, retry, tokenizer)
            self.issued[row["slot"]] = row
            self.tries[row["request_index"]] += 1
            rows.append(row)
            fresh.append(row)
        self._issued_writer.extend(fresh)
        self._issued_writer.flush()
        return rows

    # ---- outcomes --------------------------------------------------------------------------------

    def _accept(self, row: dict) -> None:
        self.outcomes[row["slot"]] = row
        if row["status"] == "complete":
            self.successful.add(self.issued[row["slot"]]["request_index"])

    def record(self, rows: list[dict]) -> None:
        for row in rows:
            self._accept(row)
        self._outcome_writer.extend(rows)

    def recovered_outcome(self, issued: dict, reason: str) -> dict:
        """Complete an issued slot from its valid JPEG, else fail it as uncertain."""
        data, problem = read_valid_jpeg(self.path_of(issued), self.size)
        row = {"slot": issued["slot"], "key": issued["key"], "finished_unix": time.time()}
        if data is not None:
            return {
                **row,
                "status": "complete",
                "path": issued["path"],
                "sha256": sha256_bytes(data),
                "width": self.size[0],
                "height": self.size[1],
                "seconds": None,
                "batch_seconds": None,
                "nsfw": None,
                "recovered": True,
                "uncertain": False,
            }
        return {
            **row,
            "status": "failed",
            "error_type": "UncertainSlot",
            "error": f"{reason}; {problem}",
            "recovered": True,
            "uncertain": True,
        }

    def recover(self) -> int:
        """Settle every slot issued by an earlier invocation that has no outcome: a valid JPEG
        completes it; with nothing published the slot is drawn again, under its own seed and
        image id, so an interrupted run ends with the pictures of an uninterrupted one."""
        open_slots = [row for slot, row in sorted(self.issued.items()) if slot not in self.outcomes]
        rows = []
        for row in open_slots:
            data, _ = read_valid_jpeg(self.path_of(row), self.size)
            if data is None:
                path = self.path_of(row)
                if path.exists():  # a torn file is kept beside the slot, not published over
                    path.replace(path.with_name(path.name + ".invalid"))
                self.reissue.add(row["slot"])
            else:
                rows.append(
                    self.recovered_outcome(row, "issued slot without an outcome after a restart")
                )
        self.record(rows)
        self._outcome_writer.flush()
        if rows or self.reissue:
            logger.warning(
                "Recovered %d issued slots without outcome: %d complete, %d drawn again",
                len(rows) + len(self.reissue),
                len(rows),
                len(self.reissue),
            )
        return len(rows) + len(self.reissue)

    def settle_unfinished(self, rows: list[dict], error: BaseException, started: float) -> None:
        """After a batch-level error: published pixels complete, the rest fail (charged).

        An interruption (not an ``Exception``) leaves unpublished slots without outcome; the next
        invocation draws them again.
        """
        settled = []
        for row in rows:
            if row["slot"] in self.outcomes:
                continue
            if self.path_of(row).exists():
                settled.append(self.recovered_outcome(row, "published before a batch error"))
            elif isinstance(error, Exception):
                settled.append(
                    {
                        "slot": row["slot"],
                        "key": row["key"],
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "seconds": time.perf_counter() - started,
                        "finished_unix": time.time(),
                        "recovered": False,
                        "uncertain": False,
                    }
                )
        self.record(settled)

    def close(self) -> None:
        self._issued_writer.close()
        self._outcome_writer.close()

    # ---- summary ---------------------------------------------------------------------------------

    def outcome(self) -> GenerationOutcome:
        rows = []
        counts = {"complete": 0, "failed": 0, "uncertain": 0, "open": 0, "recovered": 0}
        for slot, issued in sorted(
            self.issued.items(), key=lambda item: (item[1]["request_index"], item[1]["retry"])
        ):
            outcome = self.outcomes.get(slot)
            if outcome is None:
                counts["open"] += 1
                continue
            counts["recovered"] += bool(outcome.get("recovered"))
            if outcome["status"] == "complete":
                counts["complete"] += 1
            else:
                counts["uncertain" if outcome.get("uncertain") else "failed"] += 1
            rows.append({**issued, **outcome})
        unserved = [i for i in range(self.n) if i not in self.successful]
        exhausted = ()
        if self.stop_on_exhaustion:
            exhausted = tuple(
                self.requests[i].caption_id for i in unserved if self.tries[i] >= self.attempts
            )
        counts.update(
            issued=len(self.issued),
            requests=self.n,
            pending=sum(self.tries[i] < self.attempts for i in unserved),
            exhausted=len(exhausted),
            budget_policy=BUDGET_POLICY,
        )
        return GenerationOutcome(tuple(rows), counts, exhausted)
