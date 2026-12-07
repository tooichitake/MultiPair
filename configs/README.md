# Configuration profiles

A profile is a TOML file; every table of it maps onto a frozen dataclass of the package
`src/caption_curation/config/`, and the resolved configuration of a run is written to every stage
directory (`config.json`).

- **The dataclasses are the reference.** What a key means, its unit, its default and the decision
  behind the default are the comment above its field; the purpose of a section is its class
  docstring. This file names every key with its section, scope and host flag and does not repeat the
  comments (a second copy only goes stale); `tests/unit/config/test_config_reference.py` fails when a
  section is missing here or a key has no comment. A profile lists only what differs for its source,
  and a line that restates a default (or the parent's value) is an error caught by
  `tests/unit/config/test_config_profiles.py`.
- **Unknown keys raise.** A key the dataclass does not have is a `KeyError` that names the table
  and the allowed keys, and a value of the wrong type is a `TypeError`. A profile is also checked
  against the registry when it loads (`profile_validation.py`): the arms of `[training] methods` are
  registered and distinct; `[audit] arms` are registered, distinct, trained by the profile and list
  the baselines before the other arms; the control is registered and the panel sizes are positive
  (a human panel is no larger than the rated one); `[training] windows` is a positive integer;
  `[evaluation] benchmarks` is a non-empty list of distinct registered benchmarks whose first has a
  Karpathy release, and for a released pool it is the source's own name; `[evaluation] metrics`
  contains CIDEr; `[training] captioner` is registered, its section has a setting for every
  benchmark the profile decodes, and a smoke profile names a run tree of its own.
  `tests/unit/core/test_registry.py` loads every profile in this directory.
- **Resolution order:** the dataclass defaults, the profile's `extends` chain (a child replaces a
  list, it never merges it: a profile that changes `[training] methods` restates `[audit] arms`),
  the profile, the git-ignored `machine.toml` beside it. A different configuration hash on
  `--resume` is a warning, never a stop (see "Scopes and host keys").
- **Constants are not keys.** A setting no profile changes (batch sizes of the encoders, tile sizes
  of the retrieval, the flow's search tolerances, the step budget's reference arm, the checkpoint
  rule, the runs directory, the dataset catalog `configs/datasets.toml`) is a constant next to the
  code that uses it.
- **Stage 04 has no table.** The pair construction is the method; the share of the captions an
  arm renders, the selector, the construction and the renderer are the arm's registry recipe
  (`SelectionRecipe`, `PairingRecipe`), and the constants of the construction are in
  `pairing/construction.py` and `pairing/passes.py` with their decisions.

## Sections

| table | dataclass | module (`src/caption_curation/config/`) |
|---|---|---|
| `[experiment]` | `ExperimentConfig` | `source.py` |
| `[source]` | `SourceConfig` | `source.py` |
| `[models]` | `ModelsConfig` | `source.py` |
| `[sync]` | `SyncConfig` | `source.py` |
| `[sd_pool]`, `[sd_pool_execution]` | `GenerationConfig`, `GenerationExecutionConfig` | `render.py` |
| `[render]`, `[render_execution]` | `RenderConfig`, `GenerationExecutionConfig` | `render.py` |
| `[redraw]` | `RedrawConfig` | `render.py` |
| `[selection]` | `SelectionConfig` | `curation.py` |
| `[training]` | `TrainingConfig` | `run.py` |
| `[evaluation]` | `EvaluationConfig` | `run.py` |
| `[audit]`, `[audit.engine]` | `AuditConfig`, `EngineConfig` | `run.py` |
| `[pcmnet]` | `PcmnetConfig` (on `CaptionerRecipe`, `captioner.py`) | `pcmnet.py` |
| `[viecap]`, `[viecap.model]`, `[viecap.retrieval.<benchmark>]` | `ViecapConfig`, `ViecapModelConfig`, `RetrievalEntry` | `viecap.py` |

`[training]` holds what every captioner shares (arms, seeds, windows, precision, concurrency, the
captioner's name); the batch size, warm-up, Adam settings and beam search of a captioner are its own
section, and `[training] captioner` names the one a profile trains (`pcmnet` or `viecap`).
`[evaluation] benchmarks` names the benchmarks every fit is decoded on (`benchmarks.py`); the first
is the source's own, and for a released pool it must be the source's name. `[experiment] run` names the run tree
(see "Run tree"); `[experiment] smoke = true` marks a profile that trains a short fit that is not a
result and needs no protocol record; `[experiment] protocol` is the protocol record a formal profile
trains under. `loading.py` reads the TOML.

## Scopes and host keys

Every section has a scope (`config/scopes.py`), and some keys are host keys.

- **shared**: the section can change the products of stages 01-04, which both captioners of a
  source share. The receipts of those stages carry `Config.shared_identity`, the hash of the shared
  sections, so the profile of the second captioner finds them unchanged.
- **per captioner**: the section shapes the fits and their decodes of every captioner (stages 05 and 06).
- **recipe**: the section is the recipe of one captioner (`[pcmnet]`, `[viecap]` and the tables
  under it). These sections are the list of the captioners: the registry takes the name, the stage
  module and the title of each from them.
- **neither**: the section changes no product the pipeline reads (the audit rates pairs after the
  fact).
- **host key**: a setting that says where something lives or how fast it runs, never what is
  computed (`HOST_KEYS`). A host key is left out of every configuration identity and of the protocol
  record, so moving a cache or a bank, or editing `machine.toml`, invalidates no record and warns
  about nothing. `machine.toml` sets some host keys (`[experiment] memory_cgroup`, `[training]
  concurrent_fits`).

The receipts of stages 05 to 07 carry `Config.identity`, the hash of the whole configuration
without the host keys and without the recipe of the captioner the profile does not train. Both hashes only warn. The protocol record is the hard check: `[source]`,
`[models]`, `[sync]`, `[sd_pool]`, `[sd_pool_execution]`, `[render]`, `[render_execution]`,
`[redraw]` and `[selection]` are recorded whole (without host keys), `[training]`, `[evaluation]` and
the section of the captioner the profile trains by their fields; `[experiment]` and `[audit]` are not
recorded. In `[experiment]`, `study_id`, `run`, `seed`, `smoke` and `protocol` are also left out of
the shared identity: they name the tree or the record and change no product of stages 01-04. The
recipe of the captioner a profile does not train (`[viecap]` of a PCM-Net profile, `[pcmnet]` of a
ViECap profile) belongs to none of its identities, so editing it changes no hash of the profile.

## Keys

Every key of every section, with the scope of its section. A key in the "host keys" column is a host
key. A test (`tests/unit/config/test_config_scopes.py`) pins the scopes and the host keys.

| table | scope | keys | host keys |
|---|---|---|---|
| `[experiment]` | shared | `study_id`, `run`, `device`, `seed`, `smoke`, `protocol` | `min_disk_free_bytes`, `windows_backing_mount`, `memory_cgroup`, `watchdog_min_available_bytes` |
| `[source]` | shared | `name`, `pool` | |
| `[models]` | shared | `siglip_id`, `siglip_revision`, `clip_id`, `clip_revision`, `sbert_id`, `sbert_revision` | `cache_directory`, `feature_cache_directory`, `num_workers` |
| `[sync]` | shared | `forward_k`, `reverse_k`, `keep_ratio`, `score_dtype`, `boundary_tolerance` | |
| `[sd_pool]` | shared | `backend`, `model_id`, `model_revision`, `scheduler`, `width`, `height`, `num_inference_steps`, `guidance_scale`, `base_seed`, `device`, `dtype`, `batch_size`, `max_sequence_length`, `variant`, `max_attempts_per_caption` | |
| `[sd_pool_execution]` | shared | `batch_size`, `compile_denoiser`, `compile_vae`, `trim_text_encoder`, `transformer_variant`, `transformer_repo`, `transformer_revision`, `transformer_file`, `denoiser_runtime`, `tensorrt_workspace_gib`, `safety_checker` | `writer_overlap`, `torch_threads`, `tensorrt_engine_directory` |
| `[render]` | shared | `backend`, `model_id`, `model_revision`, `scheduler`, `width`, `height`, `num_inference_steps`, `guidance_scale`, `base_seed`, `device`, `dtype`, `batch_size`, `max_sequence_length` | `bank_directory`, `chunk_size` |
| `[render_execution]` | shared | `batch_size`, `compile_denoiser`, `compile_vae`, `trim_text_encoder`, `transformer_variant`, `transformer_repo`, `transformer_revision`, `transformer_file`, `denoiser_runtime`, `tensorrt_workspace_gib`, `safety_checker` | `writer_overlap`, `torch_threads`, `tensorrt_engine_directory` |
| `[redraw]` | shared | `base_seed` | `bank_directory` |
| `[selection]` | shared | `pilot_size`, `pilot_seed`, `tie_seed`, `tie_scale`, `random_seed`, `poor_match_share`, `poor_match_pool_share`, `alpha_exponents`, `num_quantiles`, `quantile_subsample`, `quantile_seed`, `embedding_mean_rows`, `min_r2`, `num_clusters`, `num_components`, `typicality_sample`, `typicality_seed`, `kmeans_batch_size`, `kmeans_max_iter`, `rare_word_shares`, `poor_quantile` | `chunk_rows` |
| `[evaluation]` | shared | `metrics`, `benchmarks`, `extended_metrics` | |
| `[training]` | per captioner | `methods`, `seeds`, `windows`, `precision`, `captioner` | `concurrent_fits` |
| `[pcmnet]` | recipe | `batch_size`, `warmup_steps`, `adam_beta1`, `adam_beta2`, `adam_epsilon`, `beam_size`, `max_length`, `decode_batch_size` | |
| `[viecap]` | recipe | `batch_size`, `warmup_steps`, `adam_beta1`, `adam_beta2`, `adam_epsilon`, `beam_size`, `max_length`, `decode_batch_size`, `learning_rate`, `weight_decay`, `gpt2_repo`, `gpt2_revision`, `mask_probability`, `max_entities`, `retrieval_top_k`, `retrieval_temperature`, `model`, `retrieval` | `vocabulary_directory` |
| `[viecap.model]` | recipe | `vocab_size`, `context_length`, `width`, `depth`, `heads`, `dropout`, `clip_dim`, `prefix_tokens`, `projector_layers`, `projector_heads`, `projector_mlp_ratio` | |
| `[viecap.retrieval.<benchmark>]` | recipe | `vocabulary`, `threshold`, `search` | |
| `[audit]` | neither | `arms`, `control`, `sample_pairs`, `render_pairs`, `human_sample_pairs`, `human_render_pairs`, `seed`, `judge_options`, `engine` | |
| `[audit] judge_options` | neither | `max_new_tokens`, `thinking_token_budget`, `constrained_json` | |
| `[audit.engine]` | neither | `max_num_seqs`, `gpu_memory_utilization`, `max_model_len`, `linear_backend`, `kv_cache_dtype`, `dtype`, `autotune_skip_ops`, `enable_prefix_caching`, `cudagraph_sizes`, `max_num_batched_tokens`, `mm_processor_cache_gb`, `v1_multiprocessing`, `reasoning_parser`, `mamba_ssm_cache_dtype`, `batch_rows`, `request_timeout_seconds`, `load_timeout_seconds`, `stall_seconds_per_row`, `min_stall_seconds`, `hang_retries` | |

`[viecap] model` and `retrieval` are the two sub-tables named in the next two rows, and `[audit]
judge_options` and `engine` the two named in the last two. `[viecap.retrieval.<benchmark>]` has one
entry per benchmark the profile decodes (`coco`, `flickr30k`, `nocaps` by default; each names the
entity vocabulary, the probability threshold and the `search`, `beam` or `greedy`, as the release's
evaluation scripts do: greedy on the Flickr30k test, beam search elsewhere); a profile's entry
adds or replaces one and cannot remove one. `[audit] arms` is an ordered list: the audit is one
stage of the source that runs after every listed arm is evaluated, and the arms listed before an arm
are the ones its pairs are compared with, so the baselines come first, and every audited arm must be
trained by the profile.

## Run tree

`runs/<study_id>/<run>/` with `run` = `[experiment] run`, or the source's name when it is empty. The
profiles of one source (the two captioners) share it: stages 01-04 (`01_prepare`,
`02_features_assignment`, `03_selection`, `04_pairing/<arm>/`) are written once, and stages 05 and
06 add the captioner as a directory level (`05_training/<captioner>/<arm>/`,
`06_evaluation/<captioner>/<arm>/`); `07_audit/` (the stage's receipt, `<arm>/` for each audited arm and
the shared `judge/`) does not depend on the captioner. A smoke
profile names a run of its own, so it never writes into the formal tree. A formal profile trains
only under a protocol record (`[experiment] protocol`, written by `tools/write_protocol.py` from
tracked profiles and committed before the run); `[experiment] smoke = true` needs none. The key
names the record of the profile: profiles that name one file are written together into it, a
profile that names another file (`coco-controls.toml`) has a record of its own, and stage 05 checks
a profile against the record it names and no other.

## Profiles

| file | content |
|---|---|
| `coco.toml` | COCO (the dataclass defaults are the COCO settings): the nine arms (`sync`, `pcmnet`, `repair`, `repair_no_render`, `repair_argmax`, `repair_no_reuse`, `repair_random`, `repair_all`, `repair_sd14`), benchmarks COCO, Flickr30k and NoCaps, the audit of `sync`, `pcmnet` and `repair` |
| `flickr30k.toml`, `cc3m.toml`, `ss1m.toml` | the other training sources: the arms `sync`, `pcmnet`, `repair`; Flickr30k is evaluated on Flickr30k and COCO, CC3M and SS1M on COCO; `ss1m.toml` extends `cc3m.toml`; CC3M and SS1M generate their initial pool with SD1.4 (`[source] pool = "generated"`) |
| `coco-viecap.toml` | SYN-ViECap as the second captioner (`[training] captioner = "viecap"`): extends `coco.toml`, the same run tree, the arms `sync`, `pcmnet`, `repair`, no audit of its own |
| `coco-controls.toml` | the control arms of the sampling question (`repair_related1`, `repair_related2`, `repair_one_image`) with the PCM-Net captioner: extends `coco.toml`, the same run tree (stages 04 to 06 under the arm names; stages 01 to 03 and the shared front end are those of the COCO run), no audit, and a protocol record of its own (`[experiment] protocol = "protocols/r22-protocol-controls.json"`), written by `tools/write_protocol.py --profile configs/coco-controls.toml`; the record of the other profiles is not written again |
| `coco-smoke.toml`, `flickr30k-smoke.toml` | smoke profiles (`[experiment] smoke = true`, `[experiment] run` names their run tree): `sync`, `pcmnet` and `repair` on COCO (`repair_all` only as far as its pairs), `sync` and `repair` on Flickr30k, two windows each; the fits are not results; the render banks are the source's |
| `coco-viecap-smoke.toml` | smoke profile of the ViECap captioner: the baseline arm `pcmnet` (no pairing stage) on two windows and one seed, to see stages 05 and 06 work and the captions stop; the fit is not a result; it trains in the run tree of `coco-smoke.toml` |
| `datasets.toml` | the dataset catalog: which prepared input (`data/raw/prepared-index.json`) serves each role; not a profile |
| `machine.toml` | this machine only (not tracked): the memory cgroup and `concurrent_fits` |

## Run an arm

```bash
python -m caption_curation.run --config configs/coco.toml --method sync --dry-run
python -m caption_curation.run --config configs/coco.toml --method sync
python -m caption_curation.run --config configs/coco.toml --stage evaluation --method sync --resume
```

The first command prints the steps, the second runs
them (the source stages once, then the arm's own stages), the third reads the arm's stored windows
again (stage 06 decodes nothing). `--method` is repeatable; without it the arms of `[training]
methods` run, each finished before the next starts. `--stage S` runs one stage and `--resume`
continues an interrupted one (see the root `README.md`). Run through `tools/run_in_cgroup.sh` to
join the memory cgroup.
