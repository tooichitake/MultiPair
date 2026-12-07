"""The blind human panel: a shuffled CSV of distinct (caption, picture) pairs with images renamed
by item number, and a separate key file that maps the items back to arms and strata.

``human_export`` writes one arm's panel; ``merge_human_exports`` joins the exports of several arms
into one panel (``tools/merge_human_panels.py``), so a rater cannot tell which arm, which role
(own or another caption's picture) or whether a render a picture belongs to.

Two directories, side by side: the *panel* directory (``human/``: ``panel.csv`` and ``images/``,
nothing else) is what a rater receives, and the *key* directory (``key/`` next to it: ``key.json``,
the summary) maps the items back and stays with the analyst. The panel holds the item number, the
caption and a renamed image only; every image is a plain byte copy under a neutral modification
time, so neither a file name, a suffix nor a timestamp tells a render from a pool picture. (The
pictures themselves differ in size and look; that cannot be hidden without re-encoding them.)
Ratings a rater has typed into ``panel.csv`` are never overwritten.
"""

from __future__ import annotations

import csv
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from ..utils.integrity import require
from ..utils.io import read_json, write_json
from .panel import PairEntry, PanelItem, distinct_pairs, strata_items

ResolvePath = Callable[[str], Path]  # a recorded image path -> the file

KEY_DIRECTORY = "key"  # beside the panel directory, never inside it
RATING_COLUMNS = ("alignment_1_to_5", "notes")  # the columns a rater fills in
NEUTRAL_TIME = 1_700_000_000  # the one modification time of every file a rater receives
SUFFIXES = {".jpeg": ".jpg", ".jpe": ".jpg", ".tif": ".tiff"}  # one spelling per format


def key_directory(panel: Path) -> Path:
    """The key directory that belongs to a panel directory: ``<panel>/../key``."""
    return Path(panel).parent / KEY_DIRECTORY


def _copy_image(source: Path, target: Path) -> None:
    """The rater's own copy: never a hard link, so nothing a rating tool does to the file can
    reach the dataset or another arm's picture. ``copyfile`` copies the bytes only (``copy2``
    keeps the modification time, which differs between the old pool pictures and new renders),
    and the copy gets one neutral time."""
    shutil.copyfile(source, target)
    os.utime(target, (NEUTRAL_TIME, NEUTRAL_TIME))


def typed_ratings(panel_csv: Path) -> int:
    """How many rows of a panel file have a rating or a note typed in."""
    with panel_csv.open(newline="", encoding="utf-8") as stream:
        return sum(
            any((row.get(column) or "").strip() for column in RATING_COLUMNS)
            for row in csv.DictReader(stream)
        )


def write_human_panel(
    output: Path,
    entries: list[PairEntry],
    seed: int,
    resolve: ResolvePath,
    key_output: Path | None = None,
) -> dict:
    """``output/panel.csv`` and ``output/images/`` (shuffled; images renamed by item number, so no
    path names an arm) and ``key_output/key.json`` (default ``key_directory(output)``; keep away
    from raters) for distinct pairs; ``resolve`` maps a recorded image path.

    The same panel again (a restart of the stage) is left as it is. A panel whose entries differ
    replaces an earlier one only while no rating has been typed into it: ratings are never
    overwritten, and the refusal says where to export the new panel instead."""
    key_output = key_directory(output) if key_output is None else Path(key_output)
    order = np.random.default_rng(seed).permutation(len(entries))
    key_path = key_output / "key.json"
    panel_path = output / "panel.csv"
    if key_path.is_file() and [item["pair_key"] for item in read_json(key_path)["items"]] == [
        entries[index].key for index in order
    ]:
        # Raters may already have typed into panel.csv, so it is kept as it is.
        return {"exported": len(entries)}
    if panel_path.is_file():
        typed = typed_ratings(panel_path)
        require(
            typed == 0,
            f"{panel_path} holds {typed} typed rating(s) and the panel now has other pairs",
            repair="Keep that file; export the new panel into another directory (move or rename "
            f"{output} and {key_output} first, or point the export at a new place)",
        )
    images = output / "images"
    shutil.rmtree(images, ignore_errors=True)  # item numbers change with the entries: no stale file
    images.mkdir(parents=True)
    key_output.mkdir(parents=True, exist_ok=True)
    keyed = []
    with panel_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item", "caption", "image", *RATING_COLUMNS])
        for number, index in enumerate(order):
            pair = entries[index]
            source = resolve(pair.image_path)
            suffix = source.suffix.lower()
            name = f"{number:05d}{SUFFIXES.get(suffix, suffix)}"
            _copy_image(source, images / name)
            writer.writerow([number, pair.caption, f"images/{name}", "", ""])
            keyed.append(
                {
                    "item": number,
                    "image": f"images/{name}",
                    "pair_key": pair.key,
                    "caption_row": pair.caption_row,
                    "caption": pair.caption,
                    "image_path": pair.image_path,
                    "is_render": pair.is_render,
                    "methods": pair.methods,
                    "roles": pair.roles,
                    "strata": pair.strata,
                    "keys": pair.items,
                    "methods_by_stratum": pair.methods_by_stratum,
                }
            )
    os.utime(panel_path, (NEUTRAL_TIME, NEUTRAL_TIME))
    os.utime(images, (NEUTRAL_TIME, NEUTRAL_TIME))
    write_json(
        key_path,
        {
            "items": keyed,
            "note": "Keep away from raters: maps blind items to methods. Each item is a distinct "
            "(caption, image) pair shared by every method in 'methods'",
        },
    )
    return {"exported": len(entries)}


def human_export(output: Path, items: list[PanelItem], seed: int, resolve: ResolvePath) -> dict:
    """The blind panel (``output``) and key (``key_directory(output)``) of an arm: every distinct
    (caption row, image) pair of its panel once, shuffled."""
    if not items:
        return {"exported": 0}
    summary = write_human_panel(output, distinct_pairs(items), seed, resolve)
    strata = strata_items(items)
    return {
        **summary,
        "items": len(items),
        "methods": sorted({item.method for item in items}),
        "strata": {
            stratum: sum(map(len, by_method.values())) for stratum, by_method in strata.items()
        },
        "strata_pairs": {
            stratum: len({item.pair_key for group in by_method.values() for item in group})
            for stratum, by_method in strata.items()
        },
    }


def merge_human_exports(
    output: Path, exports: Mapping[str, Path], seed: int, resolve: ResolvePath
) -> dict:
    """One blind panel from the human exports of several arms (``arm -> its human/ panel
    directory``; each key is read from the key directory beside it): a pair several arms share is
    exported once, the strata are named ``<arm>:<stratum>``, and the order is shuffled again, so a
    rater cannot tell which arm a picture belongs to. The merged key is written beside ``output``
    (``key_directory(output)``)."""
    merged: dict[str, PairEntry] = {}
    for arm, directory in exports.items():
        for entry in read_json(key_directory(Path(directory)) / "key.json")["items"]:
            pair = merged.setdefault(
                entry["pair_key"],
                PairEntry(
                    entry["pair_key"],
                    entry["caption_row"],
                    entry["caption"],
                    entry["image_path"],
                    entry["is_render"],
                ),
            )
            pair.items += [key for key in entry["keys"] if key not in pair.items]
            pair.methods += [m for m in entry["methods"] if m not in pair.methods]
            pair.roles.update(entry["roles"])
            for stratum, methods in entry["methods_by_stratum"].items():
                name = f"{arm}:{stratum}"
                if name not in pair.strata:
                    pair.strata.append(name)
                pair.methods_by_stratum[name] = methods
    summary = write_human_panel(Path(output), list(merged.values()), seed, resolve)
    return {**summary, "arms": sorted(exports)}
