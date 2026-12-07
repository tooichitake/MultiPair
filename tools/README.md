# Tools

Command-line helpers outside the pipeline. Run them from the repository root, through the
project's environment (`python tools/<tool>.py`). The one that
reads a source's run through the code takes the same profile as the runner (`--config
configs/<source>.toml`: `merge_human_panels.py`). Each script's module docstring is the full
description.

| Tool | What it does |
|---|---|
| `prepare_resources.py` | Prepares every input before any stage runs (the only place that downloads): raw datasets, pinned model snapshots, SPICE jars, the prepared-data index, and a `check` step. |
| `fetch_hf_snapshot.py` | Fetches one pinned Hugging Face snapshot from a mirror into the offline cache, accepting bytes only when they match the Hugging Face hashes. |
| `ranged_download.py` | Resumable multi-connection download with optional SHA-256 check (standard library only; used by `fetch_hf_snapshot.py`). |
| `fetch_viecap_objects.py` | Reads the Visual Genome objects of the ViECap release (the training filter's vocabulary) out of the release archive by HTTP range, without running the pickle's code, into `data/raw/viecap_vocabulary/` and its `SOURCES.json`; never overwrites a file. |
| `build_notebooks.py` | Builds the seven stage notebooks in `notebooks/` from their percent-format sources in `notebooks/src/`; `--check` fails when a notebook is out of date. |
| `run_in_cgroup.sh` | Runs the runner for one arm or stage inside the memory cgroup (`MEMORY_CGROUP`, default `ccjob`), after checking that the GPU holds less than 1 GiB; `PYTHON` selects the interpreter; `CPU_ONLY=1` skips the GPU check and hides the GPU (`CUDA_VISIBLE_DEVICES` empty) for a stage that needs none; it refuses to start while a process of `caption_curation.stages.training_fits` is alive (leftover fits of an earlier step; `LEFTOVER_OK=1` skips that check for a deliberate second job). |
| `write_protocol.py` | Writes the protocol record (`protocols/r22-protocol.json` by default) of one or more profiles: the selection rule and, per profile, what decides a fit (run, source, captioner, recipe, network, retrieval table, precision, arms, seeds, windows, budget reference, the settings of the pair and picture pipeline, metrics, benchmarks with their annotation hashes; not the host keys of `config/scopes.py`) and the code identity it was written from. Refuses to write while a tracked file differs from the last commit or a profile, a file it extends or the dataset catalog is untracked, and to overwrite an existing record unless `--replace`. Stage 05 of a formal profile requires it. |
| `make_report_inputs_fixture.py` | Rebuilds the fixture of the report inputs (`tests/fixtures/report_inputs/`) from the real inputs of the paper scaffold, with the cited records replaced by small copies. |
| `merge_human_panels.py` | Joins the per-arm human exports of the audit into one blind, shuffled panel (keep `key.json` away from the raters). |

<!-- Add a line to the table above for every new tool (one line: what it does, its safe default). -->
