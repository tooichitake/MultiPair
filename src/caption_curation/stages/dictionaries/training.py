"""The data dictionary of the training stage (05): the layout every captioner's fits share, with
the few places where a captioner words things differently (``CaptionerWords``, in
``training_pcmnet`` and ``training_viecap``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CaptionerWords:
    """What the dictionary says about one captioner's outputs. ``fits`` opens the scope and
    ``directory`` is the captioner's folder under ``05_training``; ``weights``, ``captioner``,
    ``identity``, ``tokens`` and ``loss`` describe the weights file, the ``captioner`` and
    ``identity`` fields of ``job.json``, the token fields of a prediction and the step losses;
    ``preparation`` (optional) is a field the captioner's stage adds to ``summary.json``."""

    fits: str
    directory: str
    weights: str
    captioner: str
    identity: str
    tokens: str
    loss: str
    preparation: str | None = None


def training_dictionary(words: CaptionerWords) -> dict:
    """``05_training/<captioner>/<method>/data_dictionary.json``."""
    dictionary = {
        "scope": f"{words.fits}, one per configured seed: a fixed number of optimizer steps in "
        "windows, and after every window the evaluated split of every benchmark of [evaluation] "
        "benchmarks decoded and scored with CIDEr (the first benchmark is the source's own; "
        "every benchmark is read at the window its own CIDEr chooses, by stage 06). Paths are "
        f"relative to 05_training/{words.directory}/<method>/; <seed> is the training seed, <NN> "
        "the window number (1-based in windows/ and in the weights files, 0-based in "
        "permutation_window_<NN>), <benchmark> a benchmark name. While a fit runs it also holds "
        "latest.json and one checkpoints/step-<step>.pt (the complete training state, <step> "
        "the optimizer step in 7 digits) with its .json sidecar: the state a restart resumes "
        "from. A completed fit has deleted both and keeps the weights of two windows",
        "files": {
            "summary.json": "the stage summary: budget, pair count and one row per fit",
            "events.jsonl": "the stage's event log: the timed 'fit' operation of every seed and "
            "one 'window' event per window",
            "seed_<seed>/job.json": "the completed fit; written last but for the deletion of the "
            "resume state, so its presence marks a finished fit",
            "seed_<seed>/budget.json": "the step budget of the fit",
            "seed_<seed>/.lock": "empty file; an advisory lock held by the process that trains "
            "the fit, so that a restart waits for a stopping process to finish its checkpoint",
            "seed_<seed>/best.json": "pointer to the window with the highest CIDEr on the "
            "source's own benchmark so far (ties keep the earlier window): the weights file of "
            "that window",
            "seed_<seed>/last.json": "pointer to the weights file of the last window (written "
            "when the fit completes; the same file as best.json's when the last window is the "
            "best)",
            "seed_<seed>/checkpoints/window-<NN>.weights.pt": words.weights,
            "seed_<seed>/checkpoints/window-<NN>.weights.pt.json": "sidecar of the weights file "
            "with its SHA-256 and bookkeeping",
            "seed_<seed>/permutation_window_<NN>.npy": "int64 [steps_per_window x batch_size]: "
            "the pair indices (rows of the method's pairs.npz) window NN trains on, in order",
            "seed_<seed>/permutation_window_<NN>.json": "identity of that permutation file",
            "seed_<seed>/step_events.jsonl": "one line per optimizer step",
            "seed_<seed>/resource_events.jsonl": "one memory reading per checkpoint",
            "seed_<seed>/windows/window_<NN>/summary.json": "the window's records, one per "
            "benchmark, and its seconds; written last, so its presence marks a finished window",
            "seed_<seed>/windows/window_<NN>/<benchmark>/predictions.jsonl": "the window's "
            "captions of the benchmark's evaluated split, one line per image in image-ID order",
            "seed_<seed>/windows/window_<NN>/<benchmark>/scores.npz": "per-image CIDEr of the "
            "window on the benchmark (deflate-compressed)",
            "seed_<seed>/window_scores.csv": "one row per window and domain (each benchmark and "
            "each subset of NoCaps): the CIDEr x100 and whether the window is the one the "
            "domain's benchmark chose",
            "seed_<seed>/training_curves.png": "training loss, learning rate with gradient norm, "
            "step and loader-wait time, and the CIDEr of every benchmark per window (the source's "
            "own solid, the others dashed; a star marks the window each benchmark chose)",
        },
        "summary.json": {
            "captioner": "the captioner of the fits: 'pcmnet' or 'viecap'",
            "method": "the method (arm) the fits belong to",
            "protocol_sha256": "SHA-256 of the protocol record the stage required (null for a "
            "smoke profile)",
            "budget": "the step budget: reference_pairs (the retained pairs of the budget "
            "reference), batch_size, windows, steps_per_window, total_steps and milestones (the "
            "step at the end of every window)",
            "pairs": "training pairs of the method",
            "fits": "by seed: best (the kept window of the source's own benchmark: benchmark, "
            "window, step, CIDEr, path, sha256) and train_seconds",
            "fit_rows": "one row per fit: seed, steps, windows, own_benchmark, best_window, "
            "best_step, best_CIDEr, chosen (by benchmark: the window, step and CIDEr its own "
            "CIDEr chose), train_seconds, passes_over_pairs, and, when their records exist, "
            "window_seconds (decode and scoring of every benchmark, mean over the windows) and "
            "peak_memory_bytes (the largest process-tree PSS reading)",
        },
        "events.jsonl": {
            "event, name, status, started_unix, wall_seconds, before, after, io, method, seed, "
            "steps": "an "
            "'operation' record: the timed fit of one seed (wall seconds; resource readings and "
            "I/O counters before and after)",
            "event, method, seed, window, step, seconds, benchmarks": "a 'window' event: the "
            "summary of one window (the same fields as the window's summary.json)",
        },
        "seed_<seed>/job.json": {
            "status": "'complete'",
            "captioner": words.captioner,
            "method, seed": "the fit",
            "budget": "the step budget (as in budget.json)",
            "steps": "optimizer steps taken (the budget's total_steps)",
            "physical_steps": "optimizer steps executed, as restored from the last checkpoint on "
            "a resume",
            "train_seconds": "wall seconds of the optimizer steps (decoding, checkpoints and "
            "loader start-up excluded)",
            "pairs": "training pairs",
            "passes_over_pairs": "samples consumed divided by the pair count",
            "precision": "the arithmetic of the training step: 'fp32' (the eager FP32 reference) "
            "or 'bf16' (BF16 autocast of the forward pass and loss); a fit continues only with "
            "the precision it started with",
            "identity": words.identity,
            "benchmarks, own_benchmark": "the benchmarks decoded in every window ([evaluation] "
            "benchmarks) and the source's own, the first",
            "windows": "one row per window: window, step and CIDEr, the CIDEr of every domain of "
            "the window by name (each benchmark and each subset of NoCaps: nocaps-in, "
            "nocaps-near, nocaps-out)",
            "best": "the window with the highest CIDEr on the own benchmark: benchmark, window, "
            "step, CIDEr, path (its weights file, relative to the fit directory) and sha256",
            "last": "the last window, as best",
            "window_decode_seconds": "wall seconds of all windows' decoding and scoring together",
            "protocol_sha256": "SHA-256 of the protocol record the fit was trained under (null "
            "for a smoke profile, which needs none); stage 06 reads the fits of an arm only if "
            "they share it",
        },
        "seed_<seed>/budget.json": {
            "reference_pairs, batch_size, windows": "the inputs of the budget",
            "steps_per_window, total_steps, milestones": "floor(reference_pairs / batch_size), "
            "windows x steps_per_window and the step at the end of every window",
        },
        "seed_<seed>/best.json": {
            "benchmark, window, step, CIDEr": "the own benchmark, the best window (1-based), its "
            "step and the benchmark's CIDEr in it",
            "path, sha256": "its weights file, relative to the fit directory, and the file's "
            "SHA-256",
        },
        "seed_<seed>/last.json": {
            "benchmark, window, step, CIDEr": "the own benchmark, the last window, its step and "
            "the benchmark's CIDEr in it",
            "path, sha256": "its weights file, relative to the fit directory, and the file's "
            "SHA-256",
        },
        "seed_<seed>/checkpoints/window-<NN>.weights.pt.json": {
            "schema, sha256, bytes": "checkpoint schema version, SHA-256 and size of the .pt file",
            "window, step, seed": "the window the weights belong to, its optimizer step and the "
            "training seed",
        },
        "seed_<seed>/permutation_window_<NN>.json": {
            "population, seed": "pairs permuted and the training seed",
            "window, global_sample_start, sample_count": "the 0-based window, its first sample in "
            "the continuous stream and its length",
        },
        "seed_<seed>/step_events.jsonl": {
            "step, cursor": "the optimizer step (1-based, cumulative) and the samples consumed "
            "after it",
            "loss, learning_rate, gradient_norm": words.loss,
            "step_seconds, loader_wait_seconds": "wall seconds of the step and the time it waited "
            "for its batch",
            "window": "the window the step belongs to (1-based)",
        },
        "seed_<seed>/resource_events.jsonl": {
            "step": "the checkpoint's optimizer step",
            "host_available_bytes, process_tree_pss_bytes": "host memory available and the PSS of "
            "the process tree",
            "cuda_free_bytes, cuda_total_bytes, cuda_max_allocated_bytes, "
            "cuda_max_reserved_bytes": "GPU memory (only when CUDA is in use)",
        },
        "seed_<seed>/windows/window_<NN>/<benchmark>/predictions.jsonl": {
            "image_id, caption": "the image and its decoded caption",
            "token_ids, log_probability, eos_reached": words.tokens,
        },
        "seed_<seed>/windows/window_<NN>/<benchmark>/scores.npz": {
            "image_ids": "the benchmark's image IDs, in the order of the columns below",
            "per_image_CIDEr": "float64 [images]: the per-image CIDEr on the benchmark's corpus",
            "subset": "(a benchmark with subsets) the subset name of every image: in, near or out",
        },
        "seed_<seed>/windows/window_<NN>/summary.json": {
            "window, step": "the window (1-based) and the optimizer step it ends at",
            "seconds": "wall seconds of the window's decoding and scoring",
            "benchmarks": "by benchmark: split (its evaluated split), images, CIDEr (the corpus "
            "score; a fraction, x100 for display), decode_seconds, score_seconds, "
            "mean_log_probability and eos_rate (the mean summed log-probability of the captions "
            "and the share that reached the end token; for SYN-ViECap the share that stopped on "
            'the tokens of "." or " ." before the length limit) and, for NoCaps, subsets (by '
            "subset: images and CIDEr, scored as a corpus of the subset's own images and "
            "references)",
        },
        "seed_<seed>/window_scores.csv": {
            "window, step, domain": "the window (1-based), its step and the domain scored",
            "CIDEr_x100, chosen": "the domain's CIDEr x100 and whether the window is the one the "
            "domain's benchmark chose (a subset is read at the window of its benchmark)",
        },
    }
    if words.preparation is not None:
        dictionary["summary.json"]["preparation"] = words.preparation
    return dictionary
