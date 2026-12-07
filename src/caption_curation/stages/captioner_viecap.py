"""The SYN-ViECap captioner of the stages: the one-time preparation (GPT-2 tokenizer, caption
arrays, entity banks) and the kit of an arm's fits.

``build_model`` is the model a fit starts from: GPT-2 from the pinned snapshot, a freshly
initialised mapping network (the fit has set its seed just before), FP32, on the profile's device.
The kit reads the CLIP global vector of every picture and never its patches.

The loss is the token NLL of the caption, the same for every arm: the pairs carry no weight.
"""

from __future__ import annotations

import logging

from ..config.viecap import ViecapConfig
from ..context import RunContext
from ..data.feature_store import method_image_arrays
from ..models.viecap import ViecapModel
from ..registry import method_spec
from ..training.viecap_kit import ViecapKit
from .benchmark_splits import window_benchmarks
from .captioner import CaptionerStage
from .dictionaries.training_viecap import VIECAP_TRAINING_DICTIONARY
from .fit_inputs import fit_budget, generated_features, load_pairs
from .layout import pool_features
from .viecap_prepare import Preparation, prepare

logger = logging.getLogger(__name__)


def build_model(viecap: ViecapConfig, preparation: Preparation, device: str) -> ViecapModel:
    """A fresh model of the profile on ``device`` (pretrained GPT-2 of the preparation's snapshot,
    new mapping network)."""
    return ViecapModel.pretrained(viecap.model, preparation.gpt2).to(device)


class ViecapStage(CaptionerStage[Preparation]):
    name = "viecap"
    dictionary = VIECAP_TRAINING_DICTIONARY
    # Three ViECap fits at once need 31.6 of the 32.6 GiB of the GPU and stall in allocator
    # retries (0.4 steps/s each against 14 steps/s for a fit alone, measured 2026-11-19 on the
    # smoke fits): the fits of an arm train one after the other.
    max_concurrent_fits = 1

    def prepare(self, ctx: RunContext) -> Preparation:
        with ctx.operation("viecap_preparation"):
            preparation = prepare(ctx)
        logger.info(
            "ViECap preparation (%.1f s): arrays %s, banks %s",
            preparation.seconds,
            preparation.arrays.identity[:12],
            {name: bank.key[:12] for name, bank in preparation.banks.items()},
        )
        return preparation

    def fit_kit(self, ctx: RunContext, method: str, prepared: Preparation) -> ViecapKit:
        """The fits of ``method`` as the loop reads them: pairs, the CLIP global vectors of the
        pictures (the pool, then the arm's renders), caption arrays, banks, budget and the
        benchmarks of the windows."""
        arrays = prepared.arrays
        pairs = load_pairs(ctx, method)
        images = method_image_arrays(
            pool_features(ctx), generated_features(ctx, method), ("clip_global",)
        )["clip_global"]
        pairs.validate(len(arrays), len(images), repeated=method_spec(method).repeats_pairs)
        return ViecapKit(
            method=method,
            pairs=pairs,
            budget=fit_budget(ctx, ctx.config.viecap),
            benchmarks=window_benchmarks(ctx),
            viecap=ctx.config.viecap,
            training=ctx.config.training,
            device=ctx.config.experiment.device,
            arrays=arrays,
            pieces=arrays.prompt_pieces(prepared.tokenizer),
            images=images,
            decoder=prepared.decoder(ctx.config.viecap.model, ctx.config.experiment.device),
            build_model=lambda device: build_model(ctx.config.viecap, prepared, device),
        )


STAGE = ViecapStage()
