# %% [markdown]
# # 07 Post-hoc audit
#
# The audit looks at the training pairs of the arms of `[audit] arms` (not at what a captioner
# writes). It runs once per source, after every one of those arms is trained and evaluated, so
# that one Q-Judger session rates the pairs of all of them and no judge competes with a benchmark
# decode. Each arm's panel depends on the arm, the control (`[audit] control`, SynC's pairs of
# stage 02) and the seed alone: `sample` (the arm's pairs of the first captions of one seeded
# order of all captions, the same order for every arm), its role views `own` / `other` (a picture
# drawn from the caption's own text, or for another caption) and `render` (pairs whose picture is
# a render), each next to the control's pair of the same captions. Audits: the diversity block of
# the pairs (no model), Q-Judger Alignment ratings with their five groups and the blind human
# panel export (`human/`: the CSV and the images renamed by item number, nothing else; the key
# sits beside it in `key/`; `audit.human.merge_human_exports` joins several arms into one blind
# panel; a panel a rater has filled in is never overwritten). The audit never feeds curation,
# routing, generation or checkpoint selection.
#
# A rating belongs to a (caption, image) pair, not to an arm: it is kept once per source in
# `07_audit/judge`, and a pair that two arms hold is rated once (the judge scores the same pair
# differently when it is asked twice). The outputs of an arm are in `07_audit/<arm>/`.

# %% tags=["parameters"]
CONFIG = None  # the runner injects CONFIG, METHOD, RESUME
METHOD = None
RESUME = False

# %%
from IPython.display import display

from caption_curation.audit import summary as audit_summary
from caption_curation.context import open_context
from caption_curation.registry import method_title
from caption_curation.stages import audit as stage
from caption_curation.stages import audit_tables as tables

assert CONFIG, "run this stage with python -m caption_curation.run (it injects CONFIG)"
ctx = open_context(CONFIG, "audit", resume=RESUME).start()
summaries = stage.run(ctx)

# %% [markdown]
# Diversity of the pairs, from the pairs and captions alone: each arm next to its control.
# Effective images is the exponential of the entropy of picture use; the divergence is the
# Jensen-Shannon distance (nats) of the word / concept counts of the captions that keep a pair
# from the source's.

# %%
for arm, summary in summaries.items():
    print(method_title(arm))
    display(tables.diversity_table(summary["diversity"]))

# %% [markdown]
# Human panel: distinct pairs exported (blind), by stratum.

# %%
for arm, summary in summaries.items():
    scalars, human_strata = tables.human_tables(summary["human"])
    print(method_title(arm))
    display(scalars.to_frame("human panel"))
    display(human_strata)

# %% [markdown]
# Q-Judger Alignment (0-100) per stratum and method as "mean [95% CI]" (bootstrap over captions),
# with the pairs, the rated and invalid (truncated, unrated) pairs, the captions and the renders.

# %%
for arm, summary in summaries.items():
    print(method_title(arm))
    display(tables.judge_table(summary["judge"]))

# %% [markdown]
# The five Alignment groups (Attributes, Actions, Layout, Relations, Scene) as `mean (captions the
# group applies to)`; a group counts only the captions it applies to.

# %%
groups = audit_summary.judge_groups(ctx.config.audit.judge_options)
for arm, summary in summaries.items():
    print(method_title(arm))
    display(tables.judge_group_table(summary["judge"], groups))

# %% [markdown]
# Paired comparisons over the captions both sides rate: per stratum the arm's pair minus the
# control's pair of the same captions, against the arms audited before it (`<stratum>:<arm>`) and
# `other_vs_own` (the arm's pictures drawn for another caption minus its own pictures of the same
# captions: the alignment cost of a borrowed picture). Q-Judger overall and groups (0-100),
# difference with its bootstrap interval over captions.

# %%
for arm, summary in summaries.items():
    print(method_title(arm))
    display(tables.paired_table(summary["judge"]))

# %%
ctx.finish()
