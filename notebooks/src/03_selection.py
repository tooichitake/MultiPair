# %% [markdown]
# # 03 Render selection
#
# Which captions of the source get a FLUX.2-klein-4B render, once for every arm that selects with
# the pilot. A pilot of uniformly drawn captions is rendered first (the render bank draws only
# what it lacks; the COCO bank covers every caption) and labelled with the **gain** its render
# brings: the SigLIP2 cosine of the caption to its render minus to its SD picture. A ridge
# regression on 101 render-free features of stage 02 and the caption's SigLIP2 text vector predicts
# the gain of every caption, and a rank-sum score (poor SD pool, large predicted gain, atypical
# text) orders all captions (the learned order, which the priority selector of `04_pairing` serves
# in groups up to each arm's share). The stage records the gates SEL (the pilot's leave-one-out R2)
# and R (the pilot's renders are in the bank and their files check out).

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import selection as stage
from caption_curation.stages import selection_tables as tables

assert CONFIG, "run this stage with python -m caption_curation.run (it injects CONFIG)"
ctx = open_context(CONFIG, "selection", resume=RESUME).start()
summary = stage.run(ctx)
summary["model"]["loo_r2"]  # the leave-one-out R2 of the pilot

# %% [markdown]
# ## Pilot and ridge
#
# The pilot's labels and the penalty the built-in leave-one-out chose. The leave-one-out R2 is the
# one quality number a new source can report (it has no label outside its pilot); the stage stops
# when it is below `[selection] min_r2`. The gates table lists SEL and R.

# %%
from IPython.display import display

display(tables.pilot_table(summary).to_frame())
display(tables.gates_table(summary))

# %% [markdown]
# ## Labels and ranking
#
# (a) the pilot's gain labels (positive: the render fits the caption better than its SD picture),
# (b) the mean predicted gain over the captions ranked first (the captions a render helps most).

# %%
from caption_curation.viz.style import show

show(tables.figure_path(ctx.output))

# %%
ctx.finish()
