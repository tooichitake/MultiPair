# %% [markdown]
# # 01 Prepare data
#
# Environment check, the training captions with their PCM-Net decoder tokens, the complete split of
# every benchmark of ``[evaluation] benchmarks`` (the Karpathy test splits of COCO and Flickr30k,
# the NoCaps validation set), the own benchmark's Karpathy validation split and the initial
# synthetic image pool: the released SynthImgCap pixels (COCO, Flickr30k) or one SD1.4 image per
# caption (CC3M, SS1M).

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import prepare as stage
from caption_curation.stages import prepare_tables as tables

assert CONFIG, "run this stage with python -m caption_curation.run (it injects CONFIG)"
ctx = open_context(CONFIG, "prepare", resume=RESUME).start()
result = stage.run(ctx)

# %% [markdown]
# ## Environment and pinned model snapshots
#
# A missing snapshot is only a warning here; the stage that needs it stops when it starts. Q-Judger
# (audit) and the FLUX.2-klein-4B renderer with its FP8 transformer (selection, pairing) are listed
# with the models of the earlier stages, so a missing download shows before the long runs.

# %%
from IPython.display import display

display(tables.environment_series(result.environment).to_frame())
display(tables.snapshot_table(result.environment))

# %% [markdown]
# ## Training captions, the initial image pool and the benchmark splits
#
# One row per prepared split; NoCaps also lists its in, near and out-of-domain subsets.

# %%
print(result.captions, "captions,", result.images, "images")
tables.benchmark_table(result.benchmarks)

# %%
tables.assets_table(result.assets)

# %%
ctx.finish()
