# MultiPair

Code for **MultiPair: Synthetic Image-Caption Data Refinement With Multiple Images per Caption for
Zero-Shot Image Captioning** (Zhiyuan Zhao).

MultiPair refines synthetic image-caption data for zero-shot image captioning. It keeps the retrieval
front end and the 90 % retention of SynC, adds renders of a stronger text-to-image model
(FLUX.2-klein-4B) for a selected share of the captions, and pairs every retained caption with several
pictures chosen by exact min-cost flows with a convex penalty on picture reuse. The baselines are the
data of PCM-Net and SynC. The default captioner is PCM-Net; SYN-ViECap is a second captioner trained
on the same pairs. The method as implemented is described in `protocols/method.md`.

The repository holds code, configurations and protocol records only. Datasets, models, generated
images and results are not included.

## Method in brief

Full text: `protocols/method.md`.

1. **Pool**: the SD1.4 picture of every caption (the source's initial pool) plus a FLUX.2-klein-4B
   render, drawn from the caption text alone, for a selected share (40 %) of the captions. A render
   bank per source (`data/raw/synthimgcap_<source>_flux4b`) only grows; a render is drawn once.
2. **Priority selection** (stage 03, `selection/`): a pilot of uniformly drawn captions is rendered;
   the alignment gain of a render is the SigLIP2 cosine of the caption to its render minus that to
   its SD picture; a ridge regression on 101 features available before any drawing plus the
   caption's SigLIP2 text vector predicts it. The render set is filled by three priority groups in
   order, the learned order inside each: the pilot, the poorly matched captions, the long captions.
3. **Multi-image pairing** (stage 04, `pairing/`): the SynC front end over the union pool, a first
   exact flow with the reuse penalty `w * sum_j n_j ln n_j` (`w` by the Kneedle rule on this pool),
   SynC's retention, then for each retained caption its own pictures and three pictures of other
   captions, one flow each.
4. **Training** (stage 05): one recipe for every arm, the same optimizer-step budget (fixed by the
   pairs of `sync`), BF16, 16 windows, seeds 1234, 1235 and 1236. PCM-Net weights each pair
   by `clamp(5 x SigLIP2 cosine, 0, 1)` except in the arm `pcmnet`, which keeps PCM-Net's own CLIP
   score; SYN-ViECap uses the plain token loss without a pair weight.

## Arms

An arm is a recipe in `src/caption_curation/registry.py` and `recipes.py`, chosen with `--method`.
Ids are labels; figures, tables and reports show the registry `title`. Every arm other than the two
baselines is MultiPair with one component changed.

| Id | Title | What differs |
|---|---|---|
| `pcmnet` | PCM-Net | the source's own pairs unfiltered, PCM-Net's own CLIP loss weight (baseline) |
| `sync` | SynC | independent argmax on the SD pool, 90 % retention (baseline; sets the step budget) |
| `repair` | MultiPair | the method |
| `repair_no_render` | Multi-image pairing, original images | the pool: multi-image pairing on the SD pool alone, no renders |
| `repair_argmax` | SynC + re-rendered images | the pairing: SynC's argmax on MultiPair's pool |
| `repair_no_reuse` | MultiPair w/o reuse penalty | the penalty: the same construction with the reuse weight fixed at 0, no search |
| `repair_random` | Random selection | the selection: a seeded uniform 40 % instead of the priority groups |
| `repair_all` | All captions re-rendered | the budget: every caption rendered (100 %) |
| `repair_sd14` | SD v1.4 instead of FLUX | the renderer: the 40 % set drawn again by SD1.4 under the `[sd_pool]` recipe |
| `repair_related1` | MultiPair, one related image | control: one image of another caption per kept caption instead of three |
| `repair_related2` | MultiPair, two related images | control: two images of other captions per kept caption instead of three |
| `repair_one_image` | MultiPair, one image per caption | control: MultiPair's pairs with every pair of a caption replaced by the caption's best pair |
| `flow` | Reuse-penalized flow | a stage-02 product that stage 03 reads; trained by no profile |

With `sync`, `repair_argmax`, `repair_no_render` and `repair` the pool {SD, SD + renders} and the
pairing {argmax, multi-image} form a 2 x 2; `repair_no_render`, `repair` and `repair_all` are the
budget curve 0 / 40 / 100 %. The arm `pcmnet` is the unfiltered data of PCM-Net whatever the
captioner; with the ViECap captioner the paper calls that fit SYN-ViECap.

The three control arms ask whether a caption is better trained with several images or only trained
more often: MultiPair gives a caption with several pairs more training samples. They use MultiPair's
pool, renders, first flow, reuse weight, retention and cut score and draw no image.
`repair_related1` and `repair_related2` run one or two of the three flows of the related images
(`PairingRecipe.other_pictures`); a flow never reads a later one, so their pairs are MultiPair's
without those of the flows left out. `repair_one_image` (construction `one_image`) keeps the
captions and the number of pairs of each and repeats the caption's best pair (the highest
round-trip score; on equal scores an own image before a related one, then the lower image row): the
sampling of the captions is MultiPair's and the variety of images per caption is gone. They are
trained by `configs/coco-controls.toml` under a protocol record of their own.

## Profiles

A profile (`configs/<name>.toml`) names a source, a captioner, the arms it trains and the benchmarks
every fit is decoded on; `configs/README.md` has every key.

| Profile | Source and pool | Captioner | Arms | Decoded on |
|---|---|---|---|---|
| `coco.toml` | COCO, released SynthImgCap pictures | PCM-Net | the nine arms from `pcmnet` to `repair_sd14` | COCO, Flickr30k, NoCaps |
| `flickr30k.toml` | Flickr30k, released pictures | PCM-Net | `sync`, `pcmnet`, `repair` | Flickr30k, COCO |
| `cc3m.toml`, `ss1m.toml` | CC3M, SS1M: a locked caption sample, one SD1.4 picture each | PCM-Net | `sync`, `pcmnet`, `repair` | COCO |
| `coco-viecap.toml` | the run tree of `coco.toml` | SYN-ViECap | `sync`, `pcmnet`, `repair` | COCO, Flickr30k, NoCaps |
| `coco-controls.toml` | the run tree of `coco.toml` | PCM-Net | `repair_related1`, `repair_related2`, `repair_one_image` | COCO, Flickr30k, NoCaps |
| `coco-smoke.toml` | a run tree of its own | PCM-Net | `sync`, `pcmnet`, `repair` | those of the formal profile |
| `coco-viecap-smoke.toml` | the run tree of `coco-smoke.toml` | SYN-ViECap | `pcmnet` | those of the formal profile |
| `flickr30k-smoke.toml` | a run tree of its own | PCM-Net | `sync`, `repair` | those of the formal profile |

The smoke profiles (`[experiment] smoke = true`) train two windows to see the GPU path work; their
fits are not results and they need no protocol record. The audit (stage 07) rates `sync`, `pcmnet`
and `repair` in the four formal PCM-Net profiles, once per source after every arm is evaluated. The COCO and Flickr30k profiles train on the released
SynthImgCap pictures; CC3M and SS1M have no released pictures and stage 01 generates their pool.

## Stages

Seven stage notebooks serve every source. Stages 01-04 are shared: both captioners of a source read
the same products. Stages 05 and 06 add the captioner as a directory level, stage 07 does not. The
notebook sources are `notebooks/src/NN_*.py` (percent format); `python tools/build_notebooks.py`
writes `notebooks/*.ipynb` (`--check` verifies them).

| Notebook | Scope | Content |
|---|---|---|
| `01_prepare` | source | environment check, captions with decoder tokens, the evaluated split of every benchmark of `[evaluation] benchmarks` and the own benchmark's validation split, the initial pool (released pictures, or the SD1.4 pool of CC3M and SS1M) |
| `02_features_assignment` | source | SynC front end features, retrieval and round-trip scores, the `pcmnet`, `sync` and `flow` pairs, data-side metrics |
| `03_selection` | source | pilot renders, alignment gains, features, ridge regression, the ranking of all captions |
| `04_pairing` | arm | the arm's render set, missing renders (or the SD1.4 redraw), the union pool, joint retrieval, the flows, `pairs.npz`, the render gain, exposure and, for the arm that renders every caption, the selection analysis |
| `05_training` | arm, per captioner | the fits (seeds, optionally concurrent); every window decodes every benchmark and stores predictions and per-image CIDEr |
| `06_evaluation` | arm, per captioner | the readings from the stored windows (nothing is decoded, no checkpoint is loaded): every metric, per seed and the mean over the seeds |
| `07_audit` | source | post-hoc audit, once after every arm of `[audit] arms` is evaluated: one Q-Judger session rates the sampled (caption, picture) pairs of all of them, the blind export of a human panel, the diversity block (the outputs are per arm, in `07_audit/<arm>/`) |

An arm runs the stages its registry recipe needs: `repair_random` and `repair_no_render` have no stage
03, and the baselines have neither stage 03 nor stage 04 (stage 02 makes them). Arms with one render
set share one SynC front end (`04_pairing/front_ends/`). `--dry-run` lists the steps of an arm. The audit
is no step of an arm: a plan ends with it (once, last) when it names every arm of `[audit] arms`
(`--method sync --method pcmnet --method repair`, or no `--method`), and `--stage audit` runs it once the arms
are evaluated; it refuses to start before that.

## Run tree

One source has one run tree, `runs/<study_id>/<run>/`, where `<run>` is `[experiment] run`, or the
source's name when it is empty. The two captioners of a source share it, so
`configs/coco-viecap.toml` trains in the tree of `configs/coco.toml` and reads its pairs; a smoke
profile names a run of its own.

```
runs/<study_id>/<run>/
    01_prepare/  02_features_assignment/  03_selection/
    04_pairing/<arm>/            04_pairing/front_ends/<key>/
    05_training/<captioner>/<arm>/seed_<seed>/windows/window_NN/<benchmark>/
    06_evaluation/<captioner>/<arm>/
    07_audit/                    receipt, events and logs of the stage
    07_audit/<arm>/              07_audit/judge/    the outputs of each audited arm, the shared ratings
runs/<study_id>/report/          the output of the report command
```

`<captioner>` is `pcmnet` or `viecap`. `src/caption_curation/stages/layout.py` lists the files of
every stage.

## Quick start

Install the environment as described in [`environment/README.md`](environment/README.md):

```bash
conda create --name multipair --override-channels --channel conda-forge --file environment/conda-explicit-linux64-py314.txt
conda activate multipair
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple -r environment/requirements-linux-py314.txt
python -m pip install --no-deps -e .
python tools/prepare_resources.py --sources coco
```

Assets without a public download are listed in `sources/DATASET_ACCESS.md`. Machine-specific
settings go into the git-ignored `configs/machine.toml` (the memory cgroup, the disk margin,
`[training] concurrent_fits`); such host keys are left out of every identity and of the protocol
record.

### Run an arm

```bash
python -m caption_curation.run --config configs/coco.toml --method repair --dry-run
python -m caption_curation.run --config configs/coco.toml --method repair
```

`--method` without `--stage` runs every stage the arm still needs, source stages first. A step whose
receipt is complete is skipped; an interrupted step refuses to start until `--resume`. Other
options: `--stage S` (one stage), `--engine python` (call the stage functions instead of executing
the notebooks), repeatable `--method`; with `--method` omitted the arms of `[training] methods` run
one after the other. `tools/run_in_cgroup.sh CONFIG [runner options]` starts the runner inside the
memory cgroup (set `PYTHON` to the environment's interpreter), refuses to start while the GPU
already holds more than 1 GiB or while a process of `caption_curation.stages.training_fits` is
alive, and takes `CPU_ONLY=1` for a stage that needs no GPU.

A formal profile trains only under a protocol record, so write it before the first fit:

```bash
python tools/write_protocol.py --profile configs/coco.toml --profile configs/coco-viecap.toml --profile configs/flickr30k.toml --profile configs/cc3m.toml --profile configs/ss1m.toml
python tools/write_protocol.py --profile configs/coco-controls.toml
```

The record of a profile is the file its `[experiment] protocol` names. The five profiles above share
`protocols/r22-protocol.json`; `configs/coco-controls.toml` names
`protocols/r22-protocol-controls.json`, so its record is written by a call of its own and the first
record stays as it is.

### Three seeds at once

An arm trains seeds 1234, 1235 and 1236 (`[training] seeds`). The seeds of one arm can run as
concurrent child processes of stage 05:

```toml
# configs/machine.toml
[training]
concurrent_fits = 3      # 1 to 3 (default 1); different arms are never trained together
```

One GPU job at a time still holds. Every fit trains with BF16 autocast and `torch.compile`
reduce-overhead (CUDA graphs) (`[training] precision = "bf16"`, the default; `"fp32"` is the eager
reference on any device and the path of the CPU tests).

### The protocol record

Every window of a fit decodes every benchmark of `[evaluation] benchmarks` and stores the predictions
and the per-image CIDEr; nothing a window scores changes how the fit trains. Stage 06 decodes nothing
and loads no checkpoint: it scores the stored predictions with every metric of `[evaluation] metrics`,
and the readings are three-seed means.

A formal profile (`smoke = false`) trains only under a protocol record, the file its
`[experiment] protocol` names (`protocols/r22-protocol.json` unless the profile names another), which
`tools/write_protocol.py` writes for the profiles it is given and which is committed before the run.
A study can have several records, one per group of profiles: a profile is checked against its own
record only, the tool refuses to write a profile into another record, and writing one record leaves
the others as they are. The record names, per profile, the fields stage 05 compares with the resolved profile: run,
source, captioner, precision, seeds, windows, the budget reference, the captioner's recipe, network
and retrieval table, `[evaluation]` (the metrics and extended metrics, the benchmarks with the hash of
each annotation file) and the sections that shape the pairs and the pool (`[source]`, `[models]`,
`[sync]`, `[sd_pool]`, `[sd_pool_execution]`, `[render]`, `[render_execution]`, `[redraw]`,
`[selection]`); the arms are listed too, and an arm outside the list is refused. Host keys, the
settings that say where something lives or how fast it runs (cache, bank and engine directories,
thread counts, chunk sizes, the memory cgroup, the disk margin and watchdog, the number of concurrent
fits; `HOST_KEYS` in `config/scopes.py`), are left out of every configuration identity and of the
record, so moving a bank or editing `configs/machine.toml` changes nothing. The same file gives every
section its scope (shared by both captioners, per captioner, or neither; `configs/README.md`).

The tool refuses to write while a tracked file differs from the last commit, or while a profile, a
file it extends or `configs/datasets.toml` is not tracked by git, and it does not overwrite a record
unless `--replace` is given; the record carries the code identity (commit, dirty flag, source tree
hash) it was written from. Stage 05 writes the record's SHA-256 into every `job.json`, refuses a
profile or arm the record does not list or that differs from it, and refuses a finished fit of
another record; stage 06 reads only fits of the record in force, of the profile's benchmarks and
window count. A configuration identity or source tree that differs from the record's only warns (the
hash policy: identity differences warn, corruption stops). A smoke profile needs no record.

## The report

The paper's numbers, tables and figures are read from the run records by one command, not by scripts
written after the fact. The command spans the run trees of the profiles in the protocol record and
only filters, averages, subtracts, counts shares, sorts and formats:

```bash
python -m caption_curation.report --protocol protocols/r22-protocol.json --inputs INPUTS --out runs/paper-l6-r22/report
python -m caption_curation.report --smoke --profile configs/coco-smoke.toml --inputs INPUTS --out SCRATCH
```

`INPUTS` is a folder, not part of this repository, of three files that are not run records: `literature.csv` (published numbers of
other methods, each with its source table and page), `history.csv` (numbers an earlier revision
measured, each with the SHA-256 of the record it cites) and `examples.json` (the registered picks of
the qualitative figures). The report validates them and lists their SHA-256 in `manifest.json`. A
formal report builds every output and stops, naming the missing file and the runner command that
makes it, when an arm, a fit or any record is missing or was written under another protocol record; a
smoke report builds what the smoke profiles can serve and lists the rest in `manifest.json`. It
writes the tidy CSV tables of the records (`results_long.csv`, `windows_long.csv`,
`checkpoint_choice.csv` and the others), the LaTeX tables, the figures, `numbers.csv` and `macros.tex`
(every number of the running text is a macro with a registered source), `data_dictionary.json` and
`manifest.json` (the SHA-256 of every input and output, the code identity and the protocol hash). A
second run on unchanged records writes the same files except the date of the manifest.
`src/caption_curation/report/README.md` lists the outputs.

## Records and safety rules

- Every stage writes into `runs/<study>/<run>/<NN_stage>[/...]`: `receipt.json`, `invocations.jsonl`,
  `config.json`, `events.jsonl`, `warnings.jsonl`, logs, the executed notebook, and outputs as NPZ,
  NPY and sharded JSONL, with a data dictionary.
- Identity differences (code, configuration, library or snapshot versions) only warn. Corruption
  and misalignment stop with a repair hint, and so does the protocol record.
- Data and features are streamed in bounded chunks; one GPU job runs at a time and FLUX and vLLM
  never share the GPU. A picture is rendered once and its features are encoded once; audit ratings
  are kept per (caption, picture) pair.
- Results are statistically, not bitwise, reproducible. The reference machine is one RTX 5090
  (32 GB) on WSL2 with 32 GB host RAM.

## Tests

```bash
python -m pytest
```

runs `tests/unit` and `tests/integration` (the tiny project, both captioners, the report) on the CPU.
Markers (`pyproject.toml`): `slow` (starts Java or runs the tiny project end to end) and `gpu` (needs
a CUDA device and the pinned models; off by default, select it with `-m gpu`).
The report tests need the TeX Gyre Termes fonts
(`environment/README.md`). `tests/gpu/fixtures/` holds golden values for the PCM-Net step and beam search. A test file sits in
the folder of the module it tests (`tests/unit/<package>/`); helpers shared by several test files are
in `tests/fakes/`. Lint: `ruff check .` and `ruff format --check .`.

## Names

The paper's terms and the code's. Words that stay different on purpose: re-render / render,
image / picture, retained / kept, related / other, alignment score / round-trip score.

| Paper | Code |
|---|---|
| MultiPair | arm `repair` (title MultiPair) |
| PCM-Net row (PCM-Net's data, own CLIP weights) | arm `pcmnet`; the captioner is `[training] captioner = "pcmnet"`, an independent setting |
| SynC row | arm `sync` |
| SYN-ViECap | `[training] captioner = "viecap"` (`configs/coco-viecap.toml`); its unfiltered-data row is the arm `pcmnet` |
| selective re-rendering | stage 03 `selection` and the render part of stage 04 |
| priority groups: pilot, poorly matched, long captions | `selection/priority.py`: `pilot`, `poor_match`, `long_captions`; `[selection] poor_match_share`, `poor_match_pool_share` |
| alignment gain g(c), gain predictor | `gain`, `GainRegressor`, `labels.npz[gain]`, `predicted_gain.npy`, `render_gain.npz` |
| rank sum pi(c) | `03_selection/ranking/score.npy`; the learned order is `ranking/order.npy` |
| multi-image pairing | stage 04 `pairing`, construction `multi_image` (`pairing/multi_image.py`); without the penalty `multi_image_no_reuse`; SynC's argmax `argmax` |
| control arms: one or two related images, one image per caption | `repair_related1`, `repair_related2` (`PairingRecipe.other_pictures`), `repair_one_image` (construction `one_image`); profile `configs/coco-controls.toml` |
| reuse penalty, `w`, `w*` | `reuse_weight`, `knee_search` (`assignment/knee.py`, `assignment/weight_record.py`) |
| own / related images | `ROLE_OWN` / `ROLE_OTHER` |
| retained captions, tau | `kept`, `cut_score` |
| alignment score s(c, v) | the round-trip score |
| re-rendered image r_c | a render (bank `synthimgcap_<source>_flux4b`); the SD1.4 redraw bank is `synthimgcap_<source>_sd14redraw` (`[redraw]`) |
| ablation rows | `sync`, `repair_argmax`, `repair_no_render`, `repair_no_reuse`, `repair`, `repair_random`, `repair_all`, `repair_sd14` |

## Layout

- `src/caption_curation/`: `config` (typed defaults and scopes), `registry` (stages, arms,
  captioners), `recipes`, `benchmarks`, `protocol`, `context`, `run` (command line),
  `notebook_runner`; `stages/` (the only glue that knows run directories); library modules that take
  explicit paths and arrays: `ingest/`, `data/`, `encoders/` (frozen encoders), `retrieval/` (SynC
  front end), `selection/`, `assignment/` (the flows, the reuse-weight search), `pairing/`,
  `render/`, `generation/` (SD1.4 and FLUX pipelines), `models/` (PCM-Net, SYN-ViECap), `training/`,
  `evaluation/`, `metrics/`, `audit/`, `vlm/` (Q-Judger vLLM engine), `report/`, `viz/`, `utils/`,
  `_vendor/` (OpenAI CLIP vision transformer, verbatim).
- `configs/`: one profile per source with only its own values (defaults are the dataclasses of
  `config/`; `configs/README.md`); `datasets.toml` maps prepared inputs to roles.
- `environment/`: package lists of the environment; `tools/`: command-line helpers (`tools/README.md`).
- `protocols/`: `method.md` (the method) and the protocol records of the runs of the paper.
  `sources/`: dataset registry and access notes.
- `data/raw/`, `data/interim/`, `models/`, `runs/` are not tracked by Git.

## License

MIT, see [`LICENSE`](LICENSE). `src/caption_curation/_vendor/openai_clip/` is OpenAI's CLIP code
under its own MIT license, kept beside it.
