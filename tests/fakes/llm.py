"""A stand-in for ``vllm.LLM`` with the output structure the worker reads (no vLLM, no GPU).

A judge request is answered with an echo of the question. Prompts containing ``CRASH`` end the
process, ``SLEEP`` blocks for a minute (timeout tests), ``HANG_ONCE`` blocks once (until the file
``$FAKE_HANG_MARKER`` exists: hang-restart tests).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Completion:
    text: str
    token_ids: list[int]
    finish_reason: str


@dataclass
class Output:
    outputs: list[Completion]
    prompt_token_ids: list[int]


@dataclass
class FakeLLM:
    calls: list[dict] = field(default_factory=list)

    def _complete(self, messages: list, spec: dict) -> tuple[Output, list[int]]:
        parts = messages[-1]["content"]  # the worker sends a list of typed parts
        texts = [part["text"] for part in parts if part["type"] == "text"]
        images = [part["image_pil"] for part in parts if part["type"] == "image_pil"]
        for image in images:
            assert image.size[0] > 0 and image.mode == "RGB"
        everything = " ".join(texts)
        if "CRASH" in everything:
            os._exit(3)
        if "SLEEP" in everything:
            time.sleep(60)
        marker = os.environ.get("FAKE_HANG_MARKER")
        if "HANG_ONCE" in everything and marker and not Path(marker).exists():
            Path(marker).touch()
            time.sleep(60)
        prompt = [1] * (len(everything.split()) + 10 * len(images))
        text = f"echo {texts[-1] if texts else ''}"
        tokens = list(range(min(len(text.split()), spec.get("max_tokens", 16))))
        return Output([Completion(text, tokens, "stop")], prompt), [id(image) for image in images]

    def chat(
        self,
        conversations: list,
        sampling: dict,
        use_tqdm: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> list[Output]:
        image_ids, outputs = [], []
        for messages in conversations:  # one sampling spec for the whole batch
            output, ids = self._complete(messages, sampling)
            outputs.append(output)
            image_ids += ids
        self.calls.append(
            {
                "rows": len(conversations),
                "image_ids": image_ids,
                "chat_template_kwargs": chat_template_kwargs,
                "sampling": sampling,
                "conversations": conversations,
            }
        )
        return outputs
