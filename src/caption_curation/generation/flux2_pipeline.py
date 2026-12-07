"""FLUX.2-klein speed helpers for the pipeline of ``backends`` (diffusers' ``Flux2KleinKVPipeline``,
called with a prompt and no reference image).

``trim_text_encoder`` removes the Qwen3 decoder layers and the LM head that the pipeline never
reads (it takes hidden states 9, 18 and 27). Layer 28 stays: transformers returns the final norm's
output as the last hidden state, so the last kept layer must come after 27. The text conditioning
is bit-identical; about 4 GB of weights leave the GPU.

``compile_blocks`` compiles every transformer block separately (the cache object of the KV
pipeline is updated inside the attention processors, which a single full-graph compile does not
allow).
"""

from __future__ import annotations

from typing import Any

import torch

# Hidden states the pipeline reads from its Qwen3 text encoder (diffusers' default).
TEXT_ENCODER_LAYERS = (9, 18, 27)


def trim_text_encoder(pipe: Any) -> None:
    """Delete the text-encoder layers after the last one read, and the LM head."""
    encoder = pipe.text_encoder
    keep = max(TEXT_ENCODER_LAYERS) + 1
    if len(encoder.model.layers) <= keep:
        return
    encoder.model.layers = encoder.model.layers[:keep]
    encoder.config.num_hidden_layers = keep
    encoder.lm_head = torch.nn.Identity()
    torch.cuda.empty_cache()


def compile_blocks(transformer: torch.nn.Module, mode: str) -> None:
    """``torch.compile`` each double-stream and single-stream block in place."""
    for block in (*transformer.transformer_blocks, *transformer.single_transformer_blocks):
        block.compile(mode=mode, dynamic=False)
