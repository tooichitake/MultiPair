# %% [markdown]
# # 04 Pairing
#
# One arm's training pairs, named by `--method`. The arm's registry recipe says which captions get
# a render and how many (the ranking of stage 03 served in groups, a seeded random draw, or none;
# FLUX.2-klein-4B, or SD1.4 for the redraw arm) and which construction builds the pairs. The renders
# come from the arm's render bank (drawn only if missing), the SynC front end
# (bidirectional Top-50, Top-15 candidates, MiniLM round-trip scores) runs over the SD pictures
# plus the renders, and the pairs of the method are built by exact flows: the first lets a caption
# leave when it has no candidate at SynC's lowest kept score, the weight w is the Kneedle weight of
# this pool, SynC's pair count is kept; each kept caption then gets its own pictures and three
# pictures of other captions (further flows at the same weight, never an own picture and never
# below the cut; only a caption that has an own picture gets the later two). The control arm that
# runs SynC's own procedure on the same pool takes every caption's best candidate instead. The
# control arms of the sampling question run one or two of the three flows of the other pictures, or
# (`one_image`) build the method's pairs and repeat the best pair of every caption.

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import pairing as stage
from caption_curation.stages import pairing_tables as tables

assert CONFIG and METHOD, "run this stage with python -m caption_curation.run --method ARM"
ctx = open_context(CONFIG, "pairing", METHOD, resume=RESUME).start()
summary = stage.run(ctx)
summary["recipe"]  # what the arm renders and how its pairs are built

# %% [markdown]
# ## Pool and invariants
#
# The SD pictures plus the arm's renders. Every invariant of the construction was checked before
# `pairs.npz` was written (the stage stops on a broken one). `renders.npz` is the file the audit
# stage reads to find the arm's render pairs and pictures.

# %%
from IPython.display import display

display(tables.pool_table(summary).to_frame())
display(tables.render_set_table(ctx.output))

# %% [markdown]
# ## Gate P
#
# What a person compares with the plan's reference at the stop after the main arm's stage 04, at
# full precision: the render set (sha256 of its int64 rows, row count, groups), the front-end key,
# the minimum score, the cut score, the reuse weight, the pair count, the invariants checked and
# failed, then the other gate quantities (share of captions that left the first flow, own and
# render shares, the renders missing from the bank: 0).

# %%
display(tables.gates_table(ctx.output, summary).to_frame())

# %% [markdown]
# ## Render gain
#
# How much closer a render is to its caption than the caption's pool picture (SigLIP2 cosine; the
# label of the stage-03 pilot over the whole render set), for the whole set and for each group of a
# priority set. The pilot group is a uniform sample of the captions; the other groups are selected,
# so their gain is partly regression to the mean.

# %%
display(tables.render_gain_table(summary))

# %% [markdown]
# ## Pairs
#
# The counts of the construction. The minimum score is SynC's lowest kept round-trip score on the
# SD pool and the kept count is SynC's; every pair reaches the cut. Own pictures are the
# caption's own SD picture and render (and those of captions with exactly the same text); the other
# pictures belong to other captions. The counts of pairs are counts of training samples: `one_image`
# lists the one picture of a caption as often as the method lists the caption.

# %%
display(tables.pairing_table(summary).to_frame())

# %% [markdown]
# ## Reuse weight
#
# The Kneedle search of the arm's own graph: `x` is the mean round-trip score lost against each
# caption's best candidate, `y` the effective number of images. An arm without a search (SynC's
# procedure on the pool has no flow; `multi_image_no_reuse` fixes the weight at 0) has an empty
# table.

# %%
from caption_curation.viz.style import show

weights = tables.weight_table(ctx.output)
display(weights)
if len(weights):
    show(ctx.output / "tradeoff" / "tradeoff.png")

# %% [markdown]
# ## Data-side metrics of the pairs
#
# Image use, feature diversity and realism of the pairs, for all pairs and for the render, own and
# other pictures apart (a scope without a pair is absent). Fields as in stage 02's metrics.

# %%
display(tables.metrics_table(summary))
show(ctx.output / "metrics" / "reuse.png")

# %%
ctx.finish()
