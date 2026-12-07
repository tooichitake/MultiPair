"""Stages 05 and 06 of the synthetic run tree: the budget and jobs of the fits, the windows, the
chosen windows and the readings of every fit and benchmark, and the per-image scores and extended
records of each reading."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from caption_curation.registry import MAIN_METHOD, METHOD_NAMES, SYNC_METHOD
from caption_curation.stages import layout
from fakes import report_paths as paths
from fakes.report_pictures import SELECTED, TEST
from fakes.report_records import (
    IMAGES,
    SourceSpec,
    invocation_log,
    level,
    savez,
    stats,
    write_csv,
    write_json,
)

DOMAINS = ("coco", "flickr30k", "nocaps", "nocaps-in", "nocaps-near", "nocaps-out")
STEPS_PER_WINDOW = 50
SAME_SCORE = 0.5  # the per-image CIDEr every arm gets on the first image of a reading
# The entity vocabularies of the ViECap captioner's preparation record, by their class counts.
VIECAP_BANKS = {
    name: {"vocabulary": name, "classes": n} for name, n in (("coco80", 80), ("vgoi", 1848))
}
NAMED_MARGIN = 0.3  # the main arm's per-image CIDEr over SynC's on a named win (under: failure)


def write_fits(
    root: Path,
    run: Path,
    source: str,
    spec: SourceSpec,
    captioner: str,
    arm: str,
    protocol_sha256: str | None,
    cider_at: Callable[[str, str, str, str, int, int], float],
) -> None:
    """The training and evaluation records of one arm with one captioner of a source;
    ``cider_at(source, arm, captioner, domain, seed, window)`` is the CIDEr of a fit at a window."""
    training = paths.arm_directory(run, "training", arm, captioner)
    evaluation = paths.arm_directory(run, "evaluation", arm, captioner)
    milestones = [STEPS_PER_WINDOW * (n + 1) for n in range(spec.windows)]
    budget = {
        "reference_pairs": 488,
        "batch_size": 4,
        "windows": spec.windows,
        "steps_per_window": STEPS_PER_WINDOW,
        "total_steps": milestones[-1],
        "milestones": milestones,
    }
    write_json(
        training / "summary.json",
        {
            "captioner": captioner,
            "method": arm,
            "protocol_sha256": protocol_sha256,
            "budget": budget,
            **({"preparation": {"banks": VIECAP_BANKS}} if captioner == "viecap" else {}),
        },
    )
    invocation_log(training)
    invocation_log(evaluation)
    readings, windows, chosen = [], [], []
    for seed in spec.seeds:
        write_json(
            training / f"seed_{seed}/job.json",
            {
                "status": "complete",
                "protocol_sha256": protocol_sha256,
                "pairs": stats(arm, source)["pairs"],
                "identity": {"pairs": "d" * 64},
                "train_seconds": 100.0 + seed % 7,
            },
        )
        for domain in DOMAINS:
            if domain.split("-")[0] not in spec.benchmarks:
                continue
            curve = [cider_at(source, arm, captioner, domain, seed, w) for w in range(spec.windows)]
            best = int(np.argmax(curve))
            windows += [
                {
                    "arm": arm,
                    "captioner": captioner,
                    "seed": seed,
                    "window": w + 1,
                    "step": milestones[w],
                    "domain": domain,
                    "CIDEr": curve[w],
                }
                for w in range(spec.windows)
            ]
            if domain in spec.benchmarks:
                chosen.append(
                    {
                        "arm": arm,
                        "captioner": captioner,
                        "seed": seed,
                        "benchmark": domain,
                        "window": best + 1,
                        "step": milestones[best],
                        "CIDEr": curve[best],
                    }
                )
            for metric, value in (
                ("CIDEr", curve[best]),
                ("Bleu_4", curve[best] / 3),
                ("METEOR", curve[best] / 4),
                ("ROUGE_L", curve[best] / 2),
                ("SPICE", curve[best] / 5),
            ):
                readings.append(
                    {
                        "arm": arm,
                        "captioner": captioner,
                        "seed": seed,
                        "domain": domain,
                        "window": best + 1,
                        "step": milestones[best],
                        "metric": metric,
                        "value": value,
                    }
                )
            write_reading(
                layout.reading_dir(evaluation, seed, domain),
                spec,
                arm,
                source,
                seed,
                domain,
                curve[best],
            )
            if spec.pictures and domain == "coco":
                from fakes import report_pictures

                report_pictures.write_window(
                    root, run, captioner, arm, seed, best + 1, milestones[best]
                )
    means = {}
    for row in readings:
        means.setdefault((row["domain"], row["metric"]), []).append(row["value"])
    readings += [
        {
            "arm": arm,
            "captioner": captioner,
            "seed": "mean",
            "domain": domain,
            "window": None,
            "step": None,
            "metric": metric,
            "value": sum(values) / len(values),
        }
        for (domain, metric), values in means.items()
    ]
    write_csv(evaluation / "readings.csv", readings)
    write_csv(evaluation / "windows.csv", windows)
    write_csv(evaluation / "selection.csv", chosen)
    write_json(evaluation / "selection.json", {"protocol_sha256": protocol_sha256})
    write_json(
        evaluation / "summary.json",
        {
            "arm": arm,
            "captioner": captioner,
            "seeds": list(spec.seeds),
            "windows": spec.windows,
            "protocol_sha256": protocol_sha256,
        },
    )


def cider(source: str, arm: str, captioner: str, domain: str, seed: int, w: int) -> float:
    """The CIDEr of a fit at window ``w``: a level per arm and captioner, noise, a slow rise."""
    base = 0.9 + 0.02 * METHOD_NAMES.index(arm) + (0.3 if captioner == "pcmnet" else 0.0)
    return base + level(source, domain, seed, w) * 0.05 + 0.002 * w


SPICE_CATEGORIES = ("All", "Object", "Attribute", "Relation", "Color", "Cardinality", "Size")


def spice_arrays(arm: str, domain: str, seed: int, score: float) -> dict[str, np.ndarray]:
    """The per-image SPICE tuples of a reading: every category has a precision, recall and F for
    the images that have tuples of it (a NaN for the others); the F of ``All`` is the reading's
    SPICE (a fifth of its CIDEr, as ``write_fits`` writes it) on every image."""
    arrays = {}
    for index, category in enumerate(SPICE_CATEGORIES):
        base = 0.1 * (index + 1) + level(arm, domain, seed, category) * 0.05
        if category == "All":
            f = np.full(IMAGES, score / 5)
            pr = np.full(IMAGES, 0.5 + level(arm, "pr") / 10)
            re = np.full(IMAGES, 0.3 + level(arm, "re") / 10)
        else:
            f = base + np.arange(IMAGES) / 100
            pr = f + 0.1
            re = f - 0.05
            for values in (f, pr, re):
                values[index::5] = np.nan  # the images with no tuple of the category
        arrays |= {f"spice_{category}_f": f, f"spice_{category}_pr": pr, f"spice_{category}_re": re}
    return arrays


def write_reading(
    directory: Path, spec: SourceSpec, arm: str, source: str, seed: int, domain: str, score: float
) -> None:
    """The scores of a fit at its chosen window on one benchmark: the per-image CIDEr and, for the
    benchmarks with extended metrics, the diversity and CHAIR records."""
    ids = [f"{domain.split('-')[0]}{index}" for index in range(IMAGES)]
    per_image = np.array([score + level(arm, seed, domain, i) * 0.1 for i in range(IMAGES)])
    per_image[0] = SAME_SCORE  # every arm scores the first image alike: an equal pair
    if domain == TEST and arm in (MAIN_METHOD, SYNC_METHOD):  # the named test images' margins
        for index, _, failure in SELECTED:
            if index:
                ahead = (arm == MAIN_METHOD) != failure
                per_image[index] = SAME_SCORE + (NAMED_MARGIN if ahead else 0.0)
    write_json(directory / "scores/corpus.json", {"image_ids": ids, "images": IMAGES})
    savez(
        directory / "scores/per_image.npz",
        CIDEr=per_image,
        **spice_arrays(arm, domain, seed, score),
    )
    if domain not in spec.benchmarks or not spec.extended:
        return
    bands = [
        {
            "band": b,
            "lower": 0.0 if b == 0 else (0.01, 0.03, 0.10)[b - 1],
            "upper": None if b == 3 else (0.01, 0.03, 0.10)[b],
            "categories": ["a"] * (b + 1),
            "instances": 100 * (b + 1),
            "hits": 50 * (b + 1) + seed % 5 + int(level(arm, domain, b) * 20),
            "recall": (50 * (b + 1) + seed % 5 + int(level(arm, domain, b) * 20)) / (100 * (b + 1)),
        }
        for b in range(4)
    ]
    write_json(
        directory / "extended.json",
        {
            "diversity": {
                "captions": IMAGES,
                "vocabulary_used": 900 + seed % 50 + int(level(arm, domain, source) * 100),
                "mean_length": 9.4,
                "unique_caption_share": 0.87,
                "distinct_1": 0.02,
                "distinct_2": 0.1,
                "copied_training_caption_share": 0.23,
                "novel_caption_share": 0.77 + level(arm, domain, source) / 10,
                "rare_word_tokens_share": 0.01,
            },
            "chair": {
                "chair_i": 0.11 + level(arm, domain, "i") / 10,
                "chair_s": 0.15 + level(arm, domain, "s") / 10,
                "object_mentions_per_caption": 1.9,
                "object_recall_micro": 0.64 + level(arm, domain) / 10,
                "object_recall_macro": 0.5,
                "recall_by_band": bands,
            },
        },
    )
    savez(
        directory / "extended_per_image.npz",
        rarity_cider__rarity_bin=np.arange(IMAGES) % 4,
    )
