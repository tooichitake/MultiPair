# %% [markdown]
# # 06 Evaluation
#
# One arm per invocation. Stage 05 decoded every benchmark of ``[evaluation] benchmarks`` in every
# window of every fit and stored the predictions and the CIDEr; this stage decodes nothing and
# loads no checkpoint. Per fit and benchmark it takes the window with the highest CIDEr on the
# benchmark's evaluated split (the earliest of equal ones; NoCaps by its overall CIDEr, its in,
# near and out-of-domain images read at the same window), then scores the stored predictions of
# that window with every metric of ``[evaluation] metrics`` and, for a benchmark, the extended
# metrics. The CIDEr recomputed here must equal the one the fit stored. A table reports the mean
# over the seeds of the per-seed values. The arms side by side are read by the report command
# (``python -m caption_curation.report``), not by this stage. Scores are shown in points (native
# score x 100) and times in hours.

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from caption_curation.context import open_context
from caption_curation.stages import evaluation as stage
from caption_curation.stages import evaluation_tables as outputs

assert CONFIG and METHOD, "run this stage with python -m caption_curation.run --method ARM"
ctx = open_context(CONFIG, "evaluation", METHOD, resume=RESUME).start()
summary = stage.run(ctx)

# %% [markdown]
# ## Chosen windows
#
# The window of every fit and benchmark (the rule is in ``selection.json``), then the fit table
# and the curves of every domain over the windows (a star marks the chosen window).

# %%
from IPython.display import Markdown, display

from caption_curation.evaluation import tables
from caption_curation.viz.style import show

selection = outputs.selection(ctx)
review = outputs.review_files(ctx)
display(Markdown(selection["rule"]))
display(tables.selection_table(selection))
display(tables.fit_table(summary["review"]["fits"]))
for path in review["curves"]:
    show(path)

# %% [markdown]
# ## Image reuse of the training pairs
#
# Pairs per image and the pool images no pair uses.

# %%
for path in review["reuse"]:
    show(path)

# %% [markdown]
# ## Readings of this arm
#
# Every metric of every domain at the chosen windows, one table per domain: a row per seed (with
# its window) and the mean.

# %%
readings = outputs.arm_readings(ctx)
for domain in summary["domains"]:
    display(Markdown(f"### {domain}"))
    display(tables.seed_table(readings, METHOD, domain).round(3))

# %%
ctx.finish()
