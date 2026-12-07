"""Display names and scale of metrics, shared by the stage's tables (evaluation.tables) and its
figure (viz.evaluation); the names of benchmarks and domains are in ``benchmarks``."""

from __future__ import annotations

SCALE = 100.0  # native score -> publication points (COCO metrics x 100)

METRIC_LABELS = {
    "Bleu_1": "BLEU-1",
    "Bleu_2": "BLEU-2",
    "Bleu_3": "BLEU-3",
    "Bleu_4": "BLEU-4",
    "METEOR": "METEOR",
    "ROUGE_L": "ROUGE-L",
    "CIDEr": "CIDEr",
    "SPICE": "SPICE",
}


def metric_label(name: str) -> str:
    return METRIC_LABELS.get(name, name.replace("_", " "))
