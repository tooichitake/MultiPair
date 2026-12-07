# %% [markdown]
# # 02 Features and assignment
#
# The shared SynC front end (SigLIP2 Top-50 retrieval both ways, Top-15 candidates, MiniLM
# round-trip scores, CLIP features for PCM-Net), then the assignments: SynC (90%), PCM-Net's
# original pool, and the exact convex flow with the reuse penalty w * sum n ln n whose w is
# selected by the registered Kneedle rule (exact knee search). Last, the data-side metrics of
# every assignment (image reuse, feature diversity and realism, word and concept retention).
#
# Encodings with the same model, revision and ordered inputs are reused from the encoder cache
# (``data/interim/features/r18-<hash>``); the retrieval and round-trip scoring are computed here.

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import features_assignment as stage
from caption_curation.stages import features_assignment_tables as tables

assert CONFIG, "run this stage with python -m caption_curation.run (it injects CONFIG)"
ctx = open_context(CONFIG, "features_assignment", resume=RESUME).start()
stage.run(ctx)

# %% [markdown]
# ## Reuse-weight trade-off
#
# `x` is the mean round-trip score lost against each caption's own best candidate, `y` the effective
# number of images. Both are min-max normalized between the ends of the weight interval and the
# selected weight maximizes `y - x`.

# %%
from IPython.display import display

from caption_curation.viz.style import show

figures = tables.figures(ctx.output)
display(tables.weight_selection(ctx.output).to_frame())
display(tables.tradeoff_table(ctx.output))
show(figures["tradeoff"])

# %% [markdown]
# ## Pairing quality of every method
#
# The same fields for every method, against each kept caption's own best candidate. `pcmnet`
# keeps pairs outside the Top-15 candidates, which have no round-trip score; `sync` keeps the 90%
# best captions (loss 0 by construction). The flow gives up a small score loss for image variety.

# %%
display(tables.pairing_quality_table(ctx.output))

# %% [markdown]
# ### Ties on the best candidate
#
# Captions with several equally good candidates make the independent argmax depend on the
# tie-break: a random tie-break already spreads the images more than the first-candidate argmax,
# and the flow spreads them much further at a small score cost.

# %%
tied, tie_breaks = tables.tie_tables(ctx.output)
display(tied.to_frame())
display(tie_breaks)

# %% [markdown]
# ## Data-side metrics of every method
#
# Chosen rows of `metrics/methods.csv` (every field stays in the CSV). Word and concept JS
# divergence is the shift of the retained captions' term distribution from the source captions'
# (0 when every caption is kept; `-` for concepts when no dependency parser is available).

# %%
display(tables.methods_table(ctx.output))

# %% [markdown]
# ### Caption retention and unused images
#
# Methods that keep every caption (`pcmnet`, `flow`) sit at 100% retention in the
# retention figure; only `sync` drops captions. Images that no pair uses (k = 0) cannot appear on
# the log-scale reuse figure, so their share is printed here.

# %%
display(tables.use_table(ctx.output))
show(figures["reuse"])
show(figures["retention"])

# %% [markdown]
# ### Concept retention by source frequency
#
# "Rare" (at most 20 captions) holds most concept types (see the first column), so the retention
# of rare types hardly separates methods; the bins below split it (1, 2-5, 6-20 captions) and keep
# the common types (21-100, >100) apart.

# %%
display(tables.concept_coverage_table(ctx.output))

# %%
ctx.finish()
