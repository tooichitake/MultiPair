# MultiPair: the method of study paper-l6-r22

This file states the method as the code implements it and the protocol the runs follow. The protocol record (`protocols/r22-protocol.json`, written by
`tools/write_protocol.py`) points here. `r22` is the revision name of the study in paths and records.

## Method

**Pool.** The SD1.4 picture of every caption (the source's initial pool: the SynC release for COCO and
Flickr30k, one generated SD1.4 picture per caption of a locked sample for CC3M and SS1M) plus a
FLUX.2-klein-4B render of the selected captions (`[render]`: 512 x 512, 4 steps, no guidance, prompt
padded to 256 tokens, the official FP8 transformer), drawn from the caption text alone with no
reference picture and no check. Renders live in an append-only bank per source
(`data/raw/synthimgcap_<source>_flux4b`) keyed by caption row; a render is drawn once and every arm
reads it. The render count is `floor(share x N)` and contains the pilot.

**Priority selection** (stage 03, `selection/`; the groups are served by `selection/priority.py`).
1. Pilot: `[selection] pilot_size` = 5,000 uniformly random captions (seed `pilot_seed`) are rendered.
2. Alignment gain `g(c)`: SigLIP2 cosine(caption, render) minus SigLIP2 cosine(caption, its SD picture).
3. Gain predictor: `RidgeCV` (penalty by leave-one-out) on 101 features available before any drawing,
   quantile-normalized, plus the caption's SigLIP2 text vector. The features describe the SD-pool
   candidates and own pictures, the first flow, hubness, the neighbourhood, the typicality of the text
   and the text itself (lengths, the source's own word frequencies, two rare-word counts whose
   thresholds are shares of the caption count, duplicates); there is no word list. A leave-one-out R2
   on the pilot below `min_r2` = 0.35 stops the stage.
4. Rank sum `pi(c)`: the rank of the lowest best SD round-trip score, plus the rank of the highest
   predicted gain, plus the rank of the distance to the nearest of 500 k-means centres of the SigLIP2
   text embeddings (atypical captions first). Its order is the learned order, `ranking/order.npy`.
5. Priority groups: the render set of `share x N` captions is filled group by group, a caption once,
   the learned order inside each: the pilot; the poorly matched captions, the first
   `round(poor_match_share x N)` captions of the learned order (pilot removed) among the
   `round(poor_match_pool_share x N)` captions with the lowest best SD round-trip score (0.0737 and
   0.135, shares of the source's captions); the long captions, those with at least `k` words
   (`len(text.split())`), `k` the largest count that leaves the render share of the captions in the
   class. A smaller share is a prefix of a larger one. On COCO at 40 %: 216,960 of 542,401 captions,
   `k` = 11. `repair_random` takes a seeded uniform share instead and needs no stage 03.

**Front end** (unchanged SynC): Top-50 SigLIP2 retrieval, Top-15 forward candidates, Top-2 reverse
references, the maximum FP16 all-MiniLM-L6-v2 round-trip score (256 tokens, FP32 encoding), over the
union pool; arms with one render set share one front end (`04_pairing/front_ends/<key>/`).

**Assignment.** An exact convex min-cost flow (`place`, optimality certified on every solve;
`assignment/flow.py`) minimizes `sum_i (1 - s_i) + 1e-8 * rank_i + w * sum_j n_j ln n_j`; `w` = 0 is
SynC's independent argmax. `w` is the Kneedle knee of the trade-off between the mean score lost against
each caption's own best candidate and the effective number of pictures (both normalized at `w` = 0 and
`w` = 1, the maximum of `y - x`), searched exactly on the interval from the training captions, on the
pool the flow runs on.

**Multi-image pairing** (stage 04, construction `multi_image`; constants in `pairing/construction.py`).
1. A first flow over the union pool at the knee `w`, with an exit arc: a caption leaves when no
   candidate reaches `min_score`, the lowest round-trip score SynC keeps on the SD pool.
2. The best `[sync] keep_ratio` (SynC's 0.9) of the pairs are kept, as many as SynC keeps; `cut_score`
   is the lowest kept score.
3. Each kept caption gets its own pictures (its SD picture and its render) that are inside its Top-15
   and at or above `cut_score`.
4. Each kept caption also gets three pictures of other captions, one flow each at the same `w`, every
   pass counting picture use from zero, never a picture drawn from its own text and never a candidate
   below `cut_score`; a kept caption without an own pair takes part in the first pass only.
5. `pairing/invariants.py` is checked on every build (every kept caption has a pair, no "other"
   picture comes from its own text, the exit rule, every flow certified).

Rules the construction applies that the steps above do not spell out: a picture drawn from the same text
as the caption counts as the caption's own (it matters where captions repeat, as in CC3M); a caption never
receives the same picture in two of its three other-picture passes; a caption's own pair of the first flow
is always kept; the first flow only decides who is kept, `cut_score` and `w`.

**Training.** One recipe for every arm. PCM-Net (CLIP ViT-B/32 patches): batch 128, fused Adam, Noam
warm-up of 2,500 steps, betas 0.6 and 0.996, epsilon 5e-9, BF16 autocast with CUDA graphs, FP32
beam-3 decoding; each pair is weighted by `clamp(5 x SigLIP2 cosine, 0, 1)`, except in the arm
`pcmnet`, which keeps PCM-Net's own CLIP score. SYN-ViECap (GPT-2, a mapping network on the CLIP
global vector, an entity prompt): batch 80, AdamW, no pair weight. Every arm of a source trains the
same number of optimizer steps, `windows x floor(retained pairs of sync / batch size)`, in 16 windows,
with seeds 1234, 1235 and 1236.

## Arms

An arm is a recipe in `registry.py` and `recipes.py`; ids are labels, reports show the title. Every arm
other than the two baselines is MultiPair with one component changed.

| Id | Title | The one change |
|---|---|---|
| `pcmnet` | PCM-Net | baseline: the source's own pairs unfiltered, PCM-Net's own loss weight |
| `sync` | SynC | baseline: independent argmax on the SD pool, 90 % retention |
| `repair` | MultiPair | the method: 40 % priority selection, FLUX renders, multi-image pairing |
| `repair_no_render` | Multi-image pairing, original images | the pool: no renders |
| `repair_argmax` | SynC + re-rendered images | the pairing: SynC's argmax on MultiPair's pool |
| `repair_no_reuse` | MultiPair w/o reuse penalty | the penalty: `w` fixed at 0, no search |
| `repair_random` | Random selection | the selection: a seeded uniform 40 % |
| `repair_all` | All captions re-rendered | the budget: 100 % |
| `repair_sd14` | SD v1.4 instead of FLUX | the renderer: the 40 % set drawn again with SD1.4 under `[sd_pool]` (20 DPM-Solver steps, guidance 7.5, a seed stream of its own, `[redraw]`) |

`flow` (the reuse-penalized flow on the SD pool) is a stage-02 product that stage 03 reads; no profile
trains it. `configs/coco.toml` trains the nine arms; the other profiles train `sync`, `pcmnet` and
`repair`.

## Control arms

Three further arms were registered on 2026-11-22, after the results of the nine COCO arms were known,
to answer a question those arms leave open. MultiPair gives a kept caption several pairs, and training
draws pairs uniformly, so a caption with several pairs is also trained more often: the gain of
several images per caption is not separated from the gain of sampling those captions more often. The
control arms are trained on the COCO source with the PCM-Net captioner, the three seeds, the same
recipe and the same step budget (`configs/coco-controls.toml`). They use MultiPair's pool, its 40 %
priority selection and FLUX renders, its first flow, reuse weight, retention and cut score, and draw
no image.

| Id | Title | What it isolates |
|---|---|---|
| `repair_related1` | MultiPair, one related image | the number of related images: one flow of the related images instead of three |
| `repair_related2` | MultiPair, two related images | the number of related images: two flows instead of three |
| `repair_one_image` | MultiPair, one image per caption | the variety of images per caption, at MultiPair's sampling of the captions |

- `repair_related1` and `repair_related2` are the method's construction with one or two images of
  other captions per kept caption (`PairingRecipe.other_pictures`). Everything else is the
  construction of `repair`: the own pairs, the rule that a kept caption without an own pair takes part
  in the first flow of the related images only, the same weight for every flow, image use counted
  from zero in every flow. A flow of the related images reads only the flows before it, so the pairs
  of these arms are exactly the pairs of `repair` without those of the flows left out. With
  `repair` (three) they vary the number of related images, and with it both the variety and the
  sampling of the captions that have an own pair.
- `repair_one_image` (construction `one_image`) is the pairs of `repair` with every pair of a caption
  replaced by the caption's best pair: the pair with the highest round-trip score among the caption's
  pairs of `repair`; on equal scores an own image before an image of another caption, then the lower
  image row. A caption with k pairs in `repair` has the same pair k times, so the number of pairs, the
  captions and how often each caption is sampled equal those of `repair`, and only the variety of
  images per caption is removed. The pair weight is that of the (caption, image) pair, as in every
  arm. Its pair file is the one file that repeats a pair; stage 04 checks that the caption of every
  pair is that of `repair`'s construction and that every caption has exactly one image.

Because they were registered after the main results, the control arms have a protocol record of their
own, `protocols/r22-protocol-controls.json`, written from `configs/coco-controls.toml`; the record of
the five other profiles, `protocols/r22-protocol.json`, is not written again and lists none of them.
The seeds, the windows and every setting of the recipe and of the pair and
picture pipeline are those of `configs/coco.toml`. The control arms are not audited.

## Protocol

- Every window of a fit decodes every benchmark of the profile and stores the predictions and the
  per-image CIDEr; nothing a window scores changes how the fit trains. A table reports the mean over
  the three seeds.
- Benchmarks: COCO and Flickr30k (Karpathy test splits) and NoCaps (its validation split). `coco.toml`
  and `coco-viecap.toml` decode all three, `flickr30k.toml` Flickr30k and COCO, `cc3m.toml` and
  `ss1m.toml` COCO.
- The arms, seeds, windows, recipes, benchmarks and
  the settings of the pair and picture pipeline are fixed in the protocol record before the first fit;
  stage 05 refuses a profile, an arm or a fit that does not match it and stage 06 reads only fits of
  the record in force. The paper's tables, figures and numbers come from
  `python -m caption_curation.report`, which computes no interval, test or decision.

## Audit (stage 07)

Post hoc only; it never enters selection, pairing or checkpoint choice. Q-Judger rates sampled
(caption, picture) pairs of `sync`, `pcmnet` and `repair` in each PCM-Net profile: `sample_pairs` pairs
of the arm, taken as whole captions from one seeded order of all captions (the same for every arm),
their role views `own` and `other`, and the `render` stratum of pairs whose picture is a render, each
next to the control's (`sync`) pair of the same captions. A rating belongs to a (caption, picture) pair
and is kept once per source. The audit is one stage of the source, run after every audited arm is trained
and evaluated: one judge session rates the pairs of all the arms' panels (a pair two panels share is rated
once), and an arm's pairs are also compared with those of the arms listed before it in `[audit] arms`.
The unit is the caption and an invalid answer is invalid, not zero. A blind panel for human raters is
exported; no human rating is part of the protocol.
