# %% [markdown]
# # 05 Fits of one arm, PCM-Net or SYN-ViECap
#
# One arm per invocation (one fit per configured seed), trained by the captioner the profile names
# (``[training] captioner``). Every arm trains the same number of optimizer steps,
# windows x floor(SynC pairs / batch). After every window the evaluated split of every benchmark of
# the profile (``[evaluation] benchmarks``: COCO, Flickr30k and NoCaps for a COCO fit, the source's
# own first) is decoded with the captioner's search (beam, or greedy where the captioner's own
# evaluation uses it) and scored with CIDEr (NoCaps also on its
# in, near and out-of-domain images). Each window's predictions and per-image scores are kept; the
# fit keeps the weights of the window with the highest CIDEr on the source's own benchmark and of
# its last window. Nothing a window scores changes how the fit trains; stage 06 reads the stored
# predictions and does the choosing. A formal profile trains only under its protocol record
# (``[experiment] protocol``), whose hash goes into every ``job.json``.

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import training as stage
from caption_curation.stages import training_tables as tables

assert CONFIG and METHOD, "run this stage with python -m caption_curation.run --method ARM"
ctx = open_context(CONFIG, "training", METHOD, resume=RESUME).start()
summary = stage.run(ctx)

# %% [markdown]
# ## Budget and fits
#
# The common step budget (every method trains the same number of optimizer steps), then one row
# per seed: the window each benchmark's CIDEr chooses (with that CIDEr), train time, seconds per
# window (every benchmark decoded and scored) and the peak memory of the process tree.

# %%
from IPython.display import display

display(tables.budget_table(summary))
display(tables.fit_table(summary))

# %% [markdown]
# ## Training curves
#
# Loss and gradient norm on log axes, learning rate, step time against the wait for the data
# loader, and the CIDEr of every benchmark per window (the source's own solid, the others dashed;
# a star marks the window each benchmark chose).

# %%
from caption_curation.viz.style import show

for curves in tables.curve_paths(ctx, METHOD):
    show(curves)

# %% [markdown]
# ## CIDEr per window
#
# One table, a block of rows per seed: the CIDEr (x100) of every domain (each benchmark and each
# subset of NoCaps) in every window. ``chosen`` marks the window each domain's benchmark chose (a
# subset is read at the window of its benchmark). (``window_scores.csv`` in each fit directory
# holds the same table.)

# %%
display(tables.window_scores(ctx, METHOD))

# %%
ctx.finish()
