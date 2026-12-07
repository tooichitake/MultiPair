"""What every captioner's fits read from the earlier stages: the pictures a pairing arm rendered,
the pairs of an arm and the common step budget (the benchmarks the windows decode are read by
``stages.benchmark_splits``).

The kit of a captioner (``stages.captioner_pcmnet``, ``stages.captioner_viecap``) is built from
these and from its own assets; the stage directories are located here, so that the training
modules know none.
"""

from __future__ import annotations

from ..config import CaptionerRecipe
from ..context import RunContext
from ..data.feature_store import FeatureStore
from ..data.pairs import Pairs
from ..registry import BUDGET_REFERENCE, method_spec
from ..training.budget import FixedStepBudget
from ..utils.integrity import require
from . import layout


def generated_features(ctx: RunContext, method: str) -> FeatureStore | None:
    """The renders' feature store of a pairing arm (stage 04; row i is image row pool size + i),
    else None."""
    if method_spec(method).producer != "pairing":
        return None
    return FeatureStore.open(ctx.require("pairing", method) / layout.FEATURES)


def load_pairs(ctx: RunContext, method: str) -> Pairs:
    """The pairs of an arm; an arm without any pair is refused here, before any fit is built (a fit
    of no pair would train for its whole budget and fail at its end)."""
    pairs = Pairs.load(layout.pairs_path(ctx, method))
    require(
        len(pairs) > 0,
        f"The arm {method} has no pair to train on",
        repair=f"Rerun the stage that produces the pairs of {method}",
    )
    return pairs


def fit_budget(ctx: RunContext, recipe: CaptionerRecipe) -> FixedStepBudget:
    """The step budget every arm of the source trains: ``[training] windows`` windows of
    floor(retained pairs of ``BUDGET_REFERENCE`` / batch size of the captioner) steps."""
    reference = load_pairs(ctx, BUDGET_REFERENCE)
    return FixedStepBudget(len(reference), recipe.batch_size, ctx.config.training.windows)
