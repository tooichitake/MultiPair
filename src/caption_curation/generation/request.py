"""Requests, seeds and image identities of a generation job: what is asked, the seed of every
attempt and the identity hashes that name the pixels, plus the job record that binds an output
directory to its requests."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..data.tables import stable_source_id
from ..utils.integrity import require, warn_if_differs
from ..utils.io import hash_json, read_json, write_json
from .recipes import CANONICAL_PIXELS, GenerationSettings

logger = logging.getLogger(__name__)

SEED_POLICY = "caption-text-phase-model-attempt-common-v3"
NAMESPACE_PREFIX = "text-to-image-generation:"
JOB_SCHEMA = "generation-job-r18-v1"  # identity string of stored job.json records, do not rename


@dataclass(frozen=True)
class GenerationRequest:
    """One requested image.

    ``caption`` is the ORIGINAL caption text and enters the seed; ``prompt`` is the text actually
    sent to the pipeline. ``attempt`` is 0 for every request the pipeline makes (a render is drawn
    once; the initial policy adds its retry index); it stays a field because it enters the seed and
    the image identity. ``key`` is unique per call. ``reference`` is always empty (generation draws
    from text): the field stays because ``asdict(request)`` is hashed into every image identity and
    every stored slot record carries it.
    """

    key: str
    caption_id: str
    caption: str
    prompt: str
    attempt: int
    reference: str = ""


def validate_requests(requests: tuple[GenerationRequest, ...]) -> None:
    keys = [request.key for request in requests]
    if len(set(keys)) != len(keys):
        raise ValueError("Generation request keys must be unique within a call")
    if len({request.caption_id for request in requests}) != len(requests):
        raise ValueError("A generation call requires unique caption IDs (one slot chain each)")
    for request in requests:
        if not request.key or not request.caption_id or not request.caption.strip():
            raise ValueError("Generation requires a key, a caption ID and the original caption")
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Generation requires a nonempty prompt")
        if type(request.attempt) is not int or request.attempt < 0:
            raise ValueError("The request attempt index must be a nonnegative integer")
        if request.reference:
            raise ValueError("Generation draws from text; a reference image is not supported")


def attempt_seed(
    caption_id: str,
    caption: str,
    *,
    phase: str,
    base_seed: int,
    model_revision: str,
    attempt_index: int,
) -> int:
    """The seed of one attempt: a digest of the caption, the policy, the model and the attempt.

    The seed is part of the image identity: the same caption, phase, base seed, model revision
    and attempt draw the same seed in every run.
    """
    seed_inputs = {
        "caption_id": caption_id,
        "caption": caption,
        "phase": phase,
        "base_seed": base_seed,
        "model_revision": model_revision,
        "attempt_index": attempt_index,
    }
    digest = sha256(json.dumps(seed_inputs, sort_keys=True).encode()).hexdigest()
    return (base_seed + int(digest[:15], 16)) % 2**63


def source_namespace(settings: GenerationSettings) -> str:
    return NAMESPACE_PREFIX + settings.model_id


def image_identity(
    request: GenerationRequest,
    settings: GenerationSettings,
    *,
    attempt_index: int,
    pixel_execution: dict | None,
) -> tuple[str, str]:
    """(image_id, content_key) of one attempt; the key covers every input that changes pixels."""
    content = {
        "settings": asdict(settings),
        "request": asdict(request),
        "attempt_index": attempt_index,
        "seed_policy": SEED_POLICY,
        "pixel_execution": pixel_execution,
    }
    key = hash_json(content)
    image_id = stable_source_id("image", source_namespace(settings), key, settings.model_revision)
    return image_id, key


def bind_job(
    out_dir: Path,
    requests: tuple[GenerationRequest, ...],
    settings: GenerationSettings,
    pixel_execution: dict | None,
) -> None:
    """Write job.json once; a resumed call must bring the same requests (slots index them).

    A job without issued slots may be rebound to new requests (with a warning).
    """
    job = {
        "schema": JOB_SCHEMA,
        "attempt_policy": settings.attempt_policy,
        "attempts_per_caption": settings.max_attempts_per_caption,
        "seed_policy": SEED_POLICY,
        "settings": asdict(settings),
        "pixel_execution": pixel_execution,
        "request_count": len(requests),
        "requests_sha256": hash_json([asdict(request) for request in requests]),
        "canonical_pixels": CANONICAL_PIXELS,
    }
    path = out_dir / "job.json"
    previous = read_json(path) if path.is_file() else None
    if previous is not None and previous.get("requests_sha256") == job["requests_sha256"]:
        for name in ("attempt_policy", "attempts_per_caption", "settings", "pixel_execution"):
            warn_if_differs(
                f"generation_{name}",
                previous.get(name),
                job[name],
                message=f"The generation {name} of {out_dir} differs from its first invocation",
            )
        return
    if previous is not None:
        require(
            not any((out_dir / "records").glob("issued-*.jsonl")),
            f"The requests of {out_dir} differ from the job that issued its slots",
            repair="Rerun with the original requests or use a new output directory",
        )
        warn_if_differs(
            "generation_requests",
            previous.get("requests_sha256"),
            job["requests_sha256"],
            message=f"{out_dir} had no issued slots; its job is rebound to the new requests",
        )
    write_json(path, job)


def templated_prompt_length(tokenizer: Any, prompt: str, settings: GenerationSettings) -> dict:
    """Tokens of a FLUX.2 klein prompt inside the Qwen3 chat template the pipeline applies, and
    whether ``max_sequence_length`` truncates it (the template's closing tokens are cut first)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    count = len(tokenizer(text, truncation=False)["input_ids"])
    truncated = count > settings.max_sequence_length
    if truncated:
        logger.warning(
            "A FLUX prompt has %d tokens with the chat template, more than max_sequence_length "
            "%d; its end is cut",
            count,
            settings.max_sequence_length,
        )
    return {"prompt_template_tokens": count, "prompt_truncated": truncated}
