"""The PCM-Net captioner of the stages: the kit of an arm's fits."""

from __future__ import annotations

import numpy as np

from ..context import RunContext
from ..data.feature_store import RowArray, load_clip_heads, method_image_arrays
from ..data.vocabulary import CaptionVocabulary, load_tag_embeddings
from ..models.pcmnet import PcmnetModelConfig
from ..registry import method_spec
from ..training.pcmnet_kit import PcmnetKit
from ..training.pcmnet_loss_weights import pair_loss_weights
from ..utils.integrity import require
from ..utils.io import read_json
from . import layout
from .benchmark_splits import window_benchmarks
from .captioner import CaptionerStage, NothingPrepared
from .dictionaries import PCMNET_TRAINING_DICTIONARY
from .fit_inputs import fit_budget, generated_features, load_pairs
from .layout import pool_features


class PcmnetStage(CaptionerStage[NothingPrepared]):
    name = "pcmnet"
    dictionary = PCMNET_TRAINING_DICTIONARY

    def prepare(self, ctx: RunContext) -> NothingPrepared:
        return NothingPrepared()

    def fit_kit(self, ctx: RunContext, method: str, prepared: NothingPrepared) -> PcmnetKit:
        """Pairs, features, tokens, loss scores, budget and model assets of one method's fits."""
        prepare = layout.prepare_dir(ctx)
        assets = read_json(prepare / layout.ASSETS)
        pairs = load_pairs(ctx, method)
        pool, generated = pool_features(ctx), generated_features(ctx, method)
        arrays = method_image_arrays(pool, generated, ("clip_patches", "clip_global"))
        tokens = prepare / layout.TOKENS
        # Token arrays are row-aligned with the caption table (token_identity.json).
        input_ids = RowArray.of(np.load(tokens / "input_ids.npy", mmap_mode="r"))
        target_ids = RowArray.of(np.load(tokens / "target_ids.npy", mmap_mode="r"))
        require(
            len({len(array) for array in arrays.values()}) == 1,
            "The CLIP patch and global features of the images have different row counts",
            repair="Rebuild the arm's feature view (rerun stage 04 for this method)",
        )
        pairs.validate(
            len(input_ids),
            len(arrays["clip_patches"]),
            repeated=method_spec(method).repeats_pairs,
        )
        vocabulary = CaptionVocabulary.from_file(ctx.path(assets["vocabulary"]))
        return PcmnetKit(
            method=method,
            pairs=pairs,
            budget=fit_budget(ctx, ctx.config.pcmnet),
            benchmarks=window_benchmarks(ctx),
            recipe=ctx.config.pcmnet,
            training=ctx.config.training,
            device=ctx.config.experiment.device,
            image_patches=arrays["clip_patches"],
            image_global=arrays["clip_global"],
            input_ids=input_ids,
            target_ids=target_ids,
            loss_weights=pair_loss_weights(
                method_spec(method).loss,
                pairs,
                pool,
                generated,
                published=tokens / "official_loss_scores.npy",
            ),
            model_config=PcmnetModelConfig(vocab_size=len(vocabulary.words)),
            vocabulary=vocabulary,
            tags=load_tag_embeddings(ctx.path(assets["tag_embeddings"])),
            heads=load_clip_heads(pool),
        )


STAGE = PcmnetStage()
