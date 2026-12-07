"""The blind human export: no arm, role or render marking in what raters see; exports merge."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest
from PIL import Image

from caption_curation.audit import human, panel
from caption_curation.utils.integrity import IntegrityError


def entry(tmp_path, name, *, methods=("arm",), roles=None, render=False, strata=("sample",)):
    """A pair whose picture is a JPEG named like a bank render; renders are newer than pool pictures
    (as on disk: the pool was drawn in October, the renders in November)."""
    path = tmp_path / f"flux4b_{name}.jpg"
    Image.new("RGB", (4, 4), (ord(name), 0, 0)).save(path)
    os.utime(path, (1_760_000_000 + (10_000_000 if render else 0), 1_760_000_000 + ord(name)))
    return panel.PairEntry(
        key=f"pair:{ord(name)}:x",
        caption_row=ord(name),
        caption=f"c {name}",
        image_path=f"flux4b_{name}.jpg",
        is_render=render,
        items=[f"{m}:{ord(name)}:1" for m in methods],
        methods=list(methods),
        strata=list(strata),
        roles=roles or dict.fromkeys(methods, 1),
        methods_by_stratum={s: list(methods) for s in strata},
    )


def test_the_panel_names_neither_the_arm_nor_the_role_nor_the_origin_of_a_picture(tmp_path):
    entries = [
        entry(tmp_path, "a", methods=("arm", "sync"), roles={"arm": 1, "sync": 0}),
        entry(tmp_path, "b", render=True, strata=("sample", "render")),
    ]
    resolve = lambda path: tmp_path / path  # noqa: E731
    human.write_human_panel(tmp_path / "out", entries, 1, resolve)
    text = (tmp_path / "out/panel.csv").read_text()
    assert next(iter(csv.reader(text.splitlines()))) == [
        "item",
        "caption",
        "image",
        "alignment_1_to_5",
        "notes",
    ]
    assert not any(word in text for word in ("arm", "sync", "render", "flux4b", "role", "own"))
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["images", "panel.csv"]
    files = sorted(path.name for path in (tmp_path / "out/images").iterdir())
    assert files == ["00000.jpg", "00001.jpg"]  # renamed by item number
    key = json.loads((tmp_path / "key/key.json").read_text())["items"]  # beside the panel folder
    by_row = {item["caption_row"]: item for item in key}
    assert by_row[ord("a")]["roles"] == {"arm": 1, "sync": 0} and not by_row[ord("a")]["is_render"]
    assert by_row[ord("b")]["is_render"] and by_row[ord("b")]["strata"] == ["sample", "render"]
    # the image of an item is the picture of its pair
    for item in key:
        shown = np.asarray(Image.open(tmp_path / "out" / item["image"]).convert("RGB"))
        assert abs(int(shown[0, 0, 0]) - item["caption_row"]) < 8


def test_writing_a_panel_again_leaves_no_picture_of_the_earlier_numbering(tmp_path):
    resolve = lambda path: tmp_path / path  # noqa: E731
    two = [entry(tmp_path, name) for name in "ab"]
    four = [entry(tmp_path, name) for name in "abcd"]
    human.write_human_panel(tmp_path / "panel", two, 1, resolve)
    human.write_human_panel(tmp_path / "panel", four, 1, resolve)
    key = json.loads((tmp_path / "key/key.json").read_text())["items"]
    assert len(key) == 4 and len(list((tmp_path / "panel/images").iterdir())) == 4


def test_restarting_keeps_a_panel_raters_may_already_have_filled(tmp_path):
    resolve = lambda path: tmp_path / path  # noqa: E731
    entries = [entry(tmp_path, "a")]
    human.write_human_panel(tmp_path / "panel", entries, 1, resolve)
    csv_path = tmp_path / "panel" / "panel.csv"
    filled = csv_path.read_text().replace(",,", ",4,", 1)
    csv_path.write_text(filled)
    human.write_human_panel(tmp_path / "panel", entries, 1, resolve)  # the same panel again
    assert csv_path.read_text() == filled


def test_the_exports_of_several_arms_merge_into_one_blind_panel(tmp_path):
    resolve = lambda path: tmp_path / path  # noqa: E731
    shared = entry(tmp_path, "a", methods=("arm", "sync"), roles={"arm": 1, "sync": 0})
    only_arm = entry(tmp_path, "b", render=True, strata=("render",))
    only_other = entry(tmp_path, "c", methods=("other",))
    for name, entries in (("arm", [shared, only_arm]), ("other", [shared, only_other])):
        human.write_human_panel(tmp_path / name / "human", entries, 1, resolve)
    merged = tmp_path / "merged" / "human"
    summary = human.merge_human_exports(
        merged,
        {"arm": tmp_path / "arm" / "human", "other": tmp_path / "other" / "human"},
        seed=9,
        resolve=resolve,
    )
    assert summary["exported"] == 3 and summary["arms"] == ["arm", "other"]  # shared once
    assert sorted(path.name for path in merged.iterdir()) == ["images", "panel.csv"]
    text = (merged / "panel.csv").read_text()
    assert not any(word in text for word in ("arm", "sync", "other", "render", "flux4b"))
    key = json.loads((tmp_path / "merged/key/key.json").read_text())["items"]
    pair_a = next(item for item in key if item["caption_row"] == ord("a"))
    assert pair_a["methods"] == ["arm", "sync"] and pair_a["roles"] == {"arm": 1, "sync": 0}
    assert set(pair_a["strata"]) == {"arm:sample", "other:sample"}
    assert next(i for i in key if i["caption_row"] == ord("b"))["is_render"]


def test_nothing_a_rater_receives_tells_a_render_from_a_pool_picture(tmp_path):
    """The rater folder holds the CSV and the renamed images only; no file name, suffix,
    modification time or CSV cell differs between renders and pool pictures (their sources do)."""
    resolve = lambda path: tmp_path / path  # noqa: E731
    entries = [
        entry(
            tmp_path,
            name,
            render=name in "bdf",
            strata=("sample", "render") if name in "bdf" else ("sample",),
        )
        for name in "abcdef"
    ]
    sources = {e.is_render: os.stat(tmp_path / e.image_path).st_mtime for e in entries}
    assert sources[True] != sources[False]  # the premise: on disk they differ
    human.write_human_panel(tmp_path / "rater", entries, 5, resolve)
    folder = tmp_path / "rater"
    names = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))
    assert names == sorted(["images", "panel.csv", *(f"images/{n:05d}.jpg" for n in range(6))])
    assert len({os.stat(path).st_mtime for path in folder.rglob("*") if path.is_file()}) == 1
    with (folder / "panel.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["item"] for row in rows] == [str(n) for n in range(6)]
    assert {row["image"] for row in rows} == {f"images/{n:05d}.jpg" for n in range(6)}
    assert {tuple(row) for row in rows} == {("item", "caption", "image", *human.RATING_COLUMNS)}
    assert all(not row["alignment_1_to_5"] and not row["notes"] for row in rows)
    # the key is beside the folder, not inside it, and says which items are renders
    assert not (folder / "key.json").exists() and (tmp_path / "key/key.json").is_file()
    key = json.loads((tmp_path / "key/key.json").read_text())["items"]
    assert sorted(item["caption_row"] for item in key if item["is_render"]) == [
        ord(c) for c in "bdf"
    ]
    # the bytes are the source's bytes
    for item in key:
        source = (tmp_path / item["image_path"]).read_bytes()
        assert (folder / item["image"]).read_bytes() == source


def test_jpeg_suffixes_are_written_in_one_spelling(tmp_path):
    first, second = entry(tmp_path, "a"), entry(tmp_path, "b")
    (tmp_path / first.image_path).rename(tmp_path / "x.JPEG")
    first.image_path = "x.JPEG"
    human.write_human_panel(tmp_path / "out", [first, second], 1, lambda path: tmp_path / path)
    assert {p.suffix for p in (tmp_path / "out/images").iterdir()} == {".jpg"}


def test_typed_ratings_are_never_overwritten_by_another_panel(tmp_path):
    resolve = lambda path: tmp_path / path  # noqa: E731
    two = [entry(tmp_path, name) for name in "ab"]
    human.write_human_panel(tmp_path / "panel", two, 1, resolve)
    csv_path = tmp_path / "panel" / "panel.csv"
    csv_path.write_text(csv_path.read_text().replace(",,", ",4,", 1))
    assert human.typed_ratings(csv_path) == 1
    typed = csv_path.read_text()
    four = [entry(tmp_path, name) for name in "abcd"]
    with pytest.raises(IntegrityError, match="typed rating") as error:
        human.write_human_panel(tmp_path / "panel", four, 1, resolve)
    assert "another directory" in str(error.value)  # the repair says where the new panel goes
    assert csv_path.read_text() == typed
    assert len(json.loads((tmp_path / "key/key.json").read_text())["items"]) == 2
    # an empty panel is replaced freely; a new directory takes the new panel
    human.write_human_panel(tmp_path / "other", four, 1, resolve, key_output=tmp_path / "k2")
    assert len(json.loads((tmp_path / "k2/key.json").read_text())["items"]) == 4
