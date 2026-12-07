"""A small ``literature.csv`` of the layout of the real one (the paper's inputs folder):
the groups, the published rows of PCM-Net and of SynC on it, the row of another captioner, a
method that retrieves, a method that lacks a metric, and the recipe rows of the text table. The
numbers are made up."""

from __future__ import annotations

from typing import Any

FIVE = ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE")
FOUR = ("BLEU-4", "METEOR", "CIDEr", "SPICE")
NOCAPS = ("nocaps_in", "nocaps_near", "nocaps_out", "nocaps_all")
FIXTURE_PAGES = {"source_table": "Table 2", "source_page": 7, "note": ""}
LARGE_ENCODER = "ViT-L/14"  # the note of a row measured with a larger image encoder


def rows(
    table: str,
    group: str,
    order: int,
    label: str,
    cite: str,
    numbers: dict[str, dict[str, float]],
    *,
    venue: str = "",
    retrieval: int = 0,
    captioner: str = "",
    indent: int = 0,
    note: str = "",
) -> list[dict[str, Any]]:
    """The rows of one method of one table: one per (setting, metric) the method reports."""
    return [
        {
            "table": table,
            "group": group,
            "order": order,
            "label": label,
            "indent": indent,
            "cite": cite,
            "venue": venue,
            "retrieval": retrieval,
            "captioner": captioner,
            "setting": setting,
            "metric": metric,
            "value": value,
            **FIXTURE_PAGES,
            "note": note,
        }
        for setting, by_metric in numbers.items()
        for metric, value in by_metric.items()
    ]


def spread(names: tuple[str, ...], first: float, step: float = 1.5) -> dict[str, float]:
    return {name: round(first + step * index, 1) for index, name in enumerate(names)}


def table_rows() -> list[dict[str, Any]]:
    """Every row of the three tables of published numbers and of the text table."""
    out: list[dict[str, Any]] = []
    # Table 1: two groups; DeCap lacks ROUGE-L
    out += rows(
        "indomain",
        "text_only",
        1,
        "DeCap",
        "decap",
        {
            "coco": spread(FOUR, 24.7),
            "flickr30k": spread(FOUR, 21.2),
        },
        venue="ICLR'23",
    )
    out += rows(
        "indomain",
        "text_only",
        2,
        "MeaCap",
        "meacap",
        {"coco": spread(FIVE, 27.2), "flickr30k": spread(FIVE, 22.3)},
        venue="CVPR'24",
        retrieval=1,
    )
    out += rows(
        "indomain",
        "synthetic",
        3,
        "NES",
        "nes",
        {"coco": spread(FOUR, 31.3), "flickr30k": spread(FOUR, 23.4)},
        venue="AAAI'26",
        retrieval=1,
    )
    out += rows(
        "indomain",
        "synthetic",
        4,
        "ReCap",
        "recap",
        {"coco": spread(FOUR, 32.4), "flickr30k": spread(FOUR, 25.1)},
        venue="MM'26",
        retrieval=1,
    )
    out += rows(
        "indomain",
        "synthetic",
        5,
        "PCM-Net",
        "pcmnet",
        {"coco": spread(FIVE, 31.5), "flickr30k": spread(FIVE, 26.9)},
        venue="ECCV'24",
    )
    out += rows(
        "indomain",
        "synthetic",
        7,
        "SynC",
        "sync",
        {"coco": spread(FIVE, 33.6), "flickr30k": spread(FIVE, 28.2)},
        venue="MM'25",
        captioner="PCM-Net",
        indent=1,
    )
    # Table 2: the two groups of Table 1 (no heading); a row of another captioner (indent 0) with
    # the NoCaps numbers only
    cross = {
        "coco2flickr": spread(FOUR, 16.3),
        "flickr2coco": spread(FOUR, 12.1),
        **{subset: {"CIDEr": 60.0 + index} for index, subset in enumerate(NOCAPS)},
    }
    out += rows("crossdomain", "text_only", 1, "DeCap", "decap", cross)
    out += rows("crossdomain", "synthetic", 2, "ViECap", "viecap", cross, retrieval=1)
    out += rows(
        "crossdomain",
        "synthetic",
        3,
        "PCM-Net",
        "pcmnet",
        {"coco2flickr": spread(FOUR, 20.8), "flickr2coco": spread(FOUR, 17.1)},
    )
    out += rows(
        "crossdomain",
        "synthetic",
        4,
        "SynC",
        "sync",
        {"coco2flickr": spread(FOUR, 22.4), "flickr2coco": spread(FOUR, 18.4)},
        captioner="PCM-Net",
        indent=1,
    )
    out += rows(
        "crossdomain",
        "synthetic",
        5,
        "SYN-ViECap + SynC",
        "sync",
        {subset: {"CIDEr": 65.7 + index} for index, subset in enumerate(NOCAPS)},
        captioner="SYN-ViECap",
    )
    # Table 3: the two groups of Table 1 (no heading)
    out += rows(
        "sources",
        "text_only",
        1,
        "DeCap",
        "decap",
        {"cc3m2coco": spread(FOUR, 8.8), "ss1m2coco": spread(FOUR, 8.9)},
    )
    out += rows("sources", "synthetic", 2, "ICSD", "icsd", {"ss1m2coco": spread(FIVE, 13.6)})
    # the rows of SynC's paper with the larger image encoder
    out += rows(
        "sources",
        "synthetic",
        3,
        "PCM-Net",
        "sync",
        {"cc3m2coco": spread(FIVE, 9.6), "ss1m2coco": spread(FIVE, 10.7)},
        note=LARGE_ENCODER,
    )
    out += rows(
        "sources",
        "synthetic",
        4,
        "SynC",
        "sync",
        {"cc3m2coco": spread(FIVE, 11.0), "ss1m2coco": spread(FIVE, 11.3)},
        captioner="PCM-Net",
        indent=1,
        note=LARGE_ENCODER,
    )
    # the second captioner: SYN-ViECap and SynC on it (COCO in five metrics, NoCaps as a whole in
    # two)
    out += rows(
        "viecap",
        "all",
        1,
        "SYN-ViECap",
        "pcmnet",
        {"coco": spread(FIVE, 26.3), "nocaps_all": {"CIDEr": 70.5, "SPICE": 10.0}},
    )
    out += rows(
        "viecap",
        "all",
        2,
        "SynC",
        "sync",
        {"coco": spread(FIVE, 27.7), "nocaps_all": {"CIDEr": 72.7, "SPICE": 10.1}},
        captioner="SYN-ViECap",
        indent=1,
    )
    # the text table: the original recipe of PCM-Net
    for order, (label, setting, name, value) in enumerate(
        (
            ("PCM-Net", "recipe", "batch_size", 32.0),
            ("PCM-Net", "recipe", "warmup_steps", 10000.0),
            ("PCM-Net", "recipe", "epochs", 12.0),
            ("SYN-ViECap", "recipe", "epochs", 15.0),
        ),
        start=1,
    ):
        out += rows("text", "all", order, label, label.lower(), {setting: {name: value}})
    return out
