"""The picks of the example figures, their pictures and fragments and the numbers of the teaser, on
the synthetic study: what a registered rule draws, that every picture is the file of the row the
figure says, the marked words against the CHAIR record, the layouts against golden files and the
error paths of the inputs."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from caption_curation.metrics.concepts import mentioned_objects
from caption_curation.metrics.objects import reference_object_counts
from caption_curation.registry import method_spec, method_title
from caption_curation.report import examples_rules
from caption_curation.report.build import build_report
from caption_curation.report.errors import BadInputError
from caption_curation.report.figure_fragments import caption_tex, pairs_fragment, sources_fragment
from caption_curation.report.macros_examples import MACROS
from caption_curation.report.read import csv_rows
from caption_curation.report.study import Study
from fakes import report_pictures as fake
from fakes.report_tree import CAPTIONS, level

GOLDEN = Path(__file__).parent / "golden" / "figures"
FRAGMENTS = (
    "fig_qual_captions",
    "fig_qual_selected",
    "fig_qual_pairs",
    "fig_qual_multi",
    "fig_s_pairs_sources",
)
SOURCES = ("coco", "flickr30k", "cc3m", "ss1m")  # the sources of the supplement's pairs figure
MAIN, SYNC = "repair", "sync"


def users_of_the_reused_picture() -> list[int]:
    """The captions SynC pairs with ``REUSED_ROW``: every ninth kept caption and the caption whose
    own picture it is."""
    return sorted({row for row in fake.KEPT if row % 9 == 0} | {fake.REUSED_ROW})


def table(out: Path, file: str = "examples.csv", **where) -> list[dict]:
    rows = csv_rows(out / file)
    return [row for row in rows if all(row[key] == value for key, value in where.items())]


def one(out: Path, **where) -> dict:
    (row,) = table(out, **where)
    return row


# ---- the draws ---------------------------------------------------------------------------------


def test_a_registered_seed_draws_the_same_images_whatever_the_library_does_with_it(
    built: Path,
) -> None:
    drawn = [row["test_index"] for row in table(built, figure="qualitative_captions", slot="image")]
    assert drawn == [7, 6, 8]  # default_rng(0).choice(range(12), 3, replace=False)
    assert drawn == [int(i) for i in np.random.default_rng(0).choice(range(12), 3, replace=False)]


def test_the_selected_figure_shows_the_named_images_in_the_order_named(built: Path) -> None:
    shown = [row["test_index"] for row in table(built, figure="qualitative_selected", slot="image")]
    assert shown == list(fake.SELECTED_IMAGES)
    named = [row["image_id"] for row in table(built, figure="qualitative_selected", slot="image")]
    assert named == [f"coco{index}" for index in fake.SELECTED_IMAGES]


def test_a_named_image_shows_the_first_reference_with_its_word_and_says_if_it_is_a_failure(
    built: Path,
) -> None:
    for number, (index, word, failure) in enumerate(fake.SELECTED):
        where = {"figure": "qualitative_selected", "example": number}
        references = fake.references("test", index)
        first = next(text for text in references if word is None or word in text)
        assert one(built, slot="reference", **where)["text"] == first
        assert one(built, slot="image", **where)["outcome"] == ("failure" if failure else "win")
    assert "umbrella" not in fake.references("test", 4)[0]  # the word picks another reference
    assert all(
        row["outcome"] is None
        for row in table(built, slot="image")
        if row["figure"] != "qualitative_selected"
    )


def test_a_test_picture_is_the_picture_of_the_test_image_the_row_names(
    written: tuple[Path, Study], built: Path
) -> None:
    for row in table(built, slot="image"):
        assert row["image_id"] == f"coco{row['test_index']}" and row["picture_kind"] == "test"
        assert row["picture_file"] == f"data/raw/coco_test/{row['image_id']}.jpg"
        data = (written[0] / row["picture_file"]).read_bytes()
        assert data == fake.jpeg_bytes("test:test", row["test_index"])
        assert row["fit_seed"] == 1235


def test_the_captions_are_the_reference_and_the_chosen_window_of_the_fit_of_the_seed(
    built: Path,
) -> None:
    other: list[bool] = []
    for figure in ("qualitative_captions", "qualitative_selected"):
        for image in table(built, figure=figure, slot="image"):
            where = {"figure": figure, "example": image["example"]}
            index = image["test_index"]
            word = {i: w for i, w, _ in fake.SELECTED}.get(index)
            if figure == "qualitative_selected" and word:
                continue  # its reference is the one that names the word (the test above)
            assert (
                one(built, slot="reference", **where)["text"] == fake.references("test", index)[0]
            )
            ids = [f"coco{i}" for i in range(12)]
            for arm in (SYNC, MAIN):
                row = one(built, slot=arm, **where)
                assert row["arm"] == arm and row["fit_seed"] == 1235
                assert row["text"] == fake.predictions(arm, 1235, ids)[index]
                other.append(fake.predictions(arm, 1234, ids)[index] != row["text"])
    assert any(other)  # the fits of the other seeds say other things


def test_a_word_is_marked_when_the_chair_record_lists_its_object_and_only_then(
    built: Path,
) -> None:
    marked = unmarked = 0
    for row in table(built, role="prediction"):
        text = row["text"]
        counts = reference_object_counts([fake.references("test", row["test_index"])])[0]
        hallucinated = mentioned_objects(text) - set(counts)
        words = text.split()
        expected = [word for word in words if mentioned_objects(word) & hallucinated]
        shown = row["marked_words"].split(";") if row["marked_words"] else []
        assert shown == expected
        for span in (row["marked_spans"] or "").split(";") if shown else []:
            start, end = map(int, span.split("-"))
            assert text[start:end] in expected
        marked += len(expected)
        unmarked += len([word for word in words if mentioned_objects(word)]) - len(expected)
    assert marked and unmarked  # the study has captions that mention supported objects too


# ---- the pair figures --------------------------------------------------------------------------


def test_the_captions_of_the_pairs_figure_have_own_and_related_pictures_and_every_picture(
    written: tuple[Path, Study], built: Path
) -> None:
    rendered = fake.render_set(MAIN, 0.4)
    position = {int(row): index for index, row in enumerate(rendered)}
    pairs = fake.pairs_of(MAIN, method_spec(MAIN).pairing, rendered)
    figure = "qualitative_training_pairs"
    captions = [row["caption_row"] for row in table(built, figure=figure, slot="caption")]
    assert captions == sorted(captions) and len(captions) == 3
    own = pairs["caption_row"][pairs["role"] == 1]
    both = np.intersect1d(own, pairs["caption_row"][pairs["role"] == 2])
    chosen = sorted(int(c) for c in np.random.default_rng(0).choice(both, 3, replace=False))
    assert captions == chosen
    for example, caption in enumerate(captions):
        rows = [
            row for row in table(built, figure=figure, example=example) if row["role"] == "picture"
        ]
        found = np.flatnonzero(pairs["caption_row"] == caption)
        order = found[np.lexsort((pairs["rank"][found], pairs["role"][found]))]
        assert [row["image_row"] for row in rows] == pairs["image_row"][order].tolist()
        assert [row["relation"] for row in rows] == [
            "own" if pairs["role"][i] == 1 else "related" for i in order
        ]
        for row in rows:
            image_row = row["image_row"]
            if image_row < CAPTIONS:
                assert row["picture_kind"] == "SD"
                assert row["picture_file"] == f"data/raw/pool_coco/{image_row:06d}.jpg"
            else:
                source = int(rendered[image_row - CAPTIONS])
                assert row["picture_kind"] == "FLUX" and position[source] == image_row - CAPTIONS
                bank = "data/raw/synthimgcap_coco_flux4b/images/000"
                assert row["picture_file"] == f"{bank}/{source:06d}.jpg"
        assert "related" in [row["relation"] for row in rows]
        assert [row["relation"] for row in rows] == sorted(
            (row["relation"] for row in rows), key=["own", "related"].index
        )  # own pictures first


def test_the_supplements_pairs_figure_draws_its_rule_in_every_source_with_every_picture(
    built: Path,
) -> None:
    rendered = fake.render_set(MAIN, 0.4)
    pairs = fake.pairs_of(MAIN, method_spec(MAIN).pairing, rendered)
    own = pairs["caption_row"][pairs["role"] == 1]
    both = np.intersect1d(own, pairs["caption_row"][pairs["role"] == 2])
    chosen = sorted(int(c) for c in np.random.default_rng(1).choice(both, 2, replace=False))
    file = "examples_sources.csv"
    figure = "qualitative_training_pairs_sources"
    assert {row["figure"] for row in table(built, file)} == {figure}
    captions = table(built, file, slot="caption")
    assert [row["source"] for row in captions] == [s for s in SOURCES for _ in range(2)]
    assert [row["example"] for row in captions] == list(range(2 * len(SOURCES)))
    for source in SOURCES:  # the fake sources share their pairs: one draw, the same captions
        assert [row["caption_row"] for row in captions if row["source"] == source] == chosen
    for example, row in enumerate(captions):
        source, caption = row["source"], row["caption_row"]
        assert row["text"] == fake.caption_text(caption)
        shown = [p for p in table(built, file, example=example) if p["role"] == "picture"]
        assert len(shown) == int((pairs["caption_row"] == caption).sum())
        assert {p["source"] for p in shown} == {source}
        for picture in shown:
            image_row = picture["image_row"]
            if image_row < CAPTIONS:
                assert picture["picture_file"] == f"data/raw/pool_{source}/{image_row:06d}.jpg"
            else:
                assert picture["picture_file"].startswith(f"data/raw/synthimgcap_{source}_flux4b/")
    assert not table(built, slot="caption", figure=figure)  # not in the table of the COCO figures
    text = (built / "figures/fig_s_pairs_sources.tex").read_text()
    for source in ("COCO", "Flickr30k", "CC3M", "SS1M"):
        assert text.count(rf"\textbf{{{source}}}") == 1  # one row per source, named once


def test_the_supplements_pairs_figure_bottom_aligns_the_captions_of_a_row() -> None:
    examples = [
        {"source": "COCO", "text": "a dog", "pictures": [("own", "SD"), ("related", "FLUX")]},
        {"source": "COCO", "text": "a cat", "pictures": [("own", "FLUX")] * 6},
        {"source": "CC3M", "text": "a bus", "pictures": [("related", "SD")]},
    ]
    text = sources_fragment(examples, "s")
    rows = text.split(r"\vspace{6pt}")
    assert len(rows) == 2 and r"\textbf{COCO}" in rows[0] and r"\textbf{CC3M}" in rows[1]
    assert rows[0].count(r"\begin{minipage}[b]{3.13in}") == 2  # two captions side by side
    assert rows[0].count(r"\strut") == 3  # the source name and the two captions
    assert "figures/s1_5.jpg" in rows[0] and "figures/s2_0.jpg" in rows[1]
    with pytest.raises(ValueError, match="does not fit"):
        sources_fragment([{"source": "COCO", "text": "x", "pictures": [("own", "SD")] * 7}], "s")


def test_the_rerendered_captions_are_drawn_from_the_render_set_with_the_two_cosines(
    built: Path,
) -> None:
    figure = "qualitative_rerendered"
    rendered = fake.render_set(MAIN, 0.4)
    positions = [
        int(p) for p in np.random.default_rng(0).choice(np.arange(len(rendered)), 3, replace=False)
    ]
    for example, position in enumerate(positions):
        row = int(rendered[position])
        assert one(built, figure=figure, example=example, slot="caption")["caption_row"] == row
        pool = one(built, figure=figure, example=example, slot="sd")
        render = one(built, figure=figure, example=example, slot="render")
        assert pool["picture_file"] == f"data/raw/pool_coco/{row:06d}.jpg"
        assert render["picture_file"].endswith(f"/images/000/{row:06d}.jpg")
        assert render["image_row"] == CAPTIONS + position and pool["image_row"] == row
        assert pool["siglip2"] == pytest.approx(0.1 + level("sd", row) / 10, abs=1e-6)
        assert render["siglip2"] == pytest.approx(0.2 + level("render", row) / 10, abs=1e-6)
        assert pool["picture_kind"] == "SD" and render["picture_kind"] == "FLUX"


# ---- the teaser --------------------------------------------------------------------------------


def test_the_teaser_has_the_own_pictures_the_related_ones_and_the_sync_pictures(
    built: Path,
) -> None:
    caption = one(built, figure="teaser", slot="caption")
    assert caption["caption_row"] == fake.TEASER_ROW and caption["text"] == fake.caption_text(17)
    sd, render = (
        one(built, figure="teaser", slot="own_sd"),
        one(built, figure="teaser", slot="own_render"),
    )
    assert (sd["paired"], render["paired"]) == (
        0,
        1,
    )  # the pool picture is dropped, the render kept
    assert render["image_row"] == CAPTIONS + 0 and render["picture_kind"] == "FLUX"
    assert sd["siglip2"] == pytest.approx(0.1 + level("sd", 17) / 10, abs=1e-6)
    assert render["siglip2"] == pytest.approx(0.2 + level("render", 17) / 10, abs=1e-6)
    related = [row for row in table(built, figure="teaser") if row["relation"] == "related"]
    assert [row["slot"] for row in related] == ["related1", "related2", "related3"]
    assert [row["rank"] for row in related] == [9, 12, 15]  # in the order of their rank
    assert [row["picture_kind"] for row in related] == ["SD", "SD", "FLUX"]
    assert one(built, figure="teaser", slot="sync")["image_row"] == 17  # SynC's picture of it


def test_the_most_reused_picture_of_sync_has_its_use_count_and_the_captions_that_are_not_shown(
    built: Path,
) -> None:
    users = users_of_the_reused_picture()
    reused = one(built, figure="teaser", slot="reused")
    assert reused["image_row"] == fake.REUSED_ROW and reused["uses"] == len(users)
    assert reused["other_captions"] == len(users) - 2
    assert reused["picture_file"] == f"data/raw/pool_coco/{fake.REUSED_ROW:06d}.jpg"
    shown = [one(built, figure="teaser", slot=f"reused_caption{i}") for i in (1, 2)]
    assert [row["caption_row"] for row in shown] == users[:2]
    assert [row["text"] for row in shown] == [fake.caption_text(row) for row in users[:2]]


def test_a_named_image_carries_the_margin_and_the_difference_of_every_seed(built: Path) -> None:
    rows = table(built, figure="qualitative_selected", slot="image")
    assert [row["cider_margin"] for row in rows] == [fake.NAMED_MARGIN_POINTS] * len(rows)
    expected = {4: "30.0", 0: "0.0", 9: "-30.0"}
    for row, (index, _, _) in zip(rows, fake.SELECTED, strict=True):
        assert str(row["cider_differences"]).split(";") == [expected[index]] * 3
    assert all(row["cider_margin"] is None for row in table(built, figure="qualitative_captions"))


def test_the_macros_of_the_teaser_and_the_counts_are_cells_of_the_table(built: Path) -> None:
    numbers = {row["macro"]: row for row in csv_rows(built / "numbers.csv")}
    users = len(users_of_the_reused_picture())
    assert numbers["teaserOtherCaptions"]["printed"] == users - 2
    assert [numbers[m.name]["printed"] for m in MACROS[1:]] == [3, 3, 3, fake.NAMED_MARGIN_POINTS]
    assert numbers["teaserOtherCaptions"]["kind"] == "record"
    assert numbers["teaserOtherCaptions"]["source_file"] == "examples.csv"


# ---- the files ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", FRAGMENTS)
def test_a_fragment_is_its_golden_file(built: Path, name: str) -> None:
    text = (built / "figures" / f"{name}.tex").read_text(encoding="utf-8")
    golden = GOLDEN / f"{name}.tex"
    if os.environ.get("REPORT_UPDATE_GOLDEN"):
        GOLDEN.mkdir(exist_ok=True)
        golden.write_text(text, encoding="utf-8")
    assert text == golden.read_text(encoding="utf-8")


def test_a_fragment_includes_the_crops_the_figure_wrote_and_labels_the_arms_by_title(
    built: Path,
) -> None:
    for name in FRAGMENTS:
        text = (built / "figures" / f"{name}.tex").read_text()
        included = [part.split("}")[0] for part in text.split("{figures/")[1:]]
        assert included and all((built / "figures" / file).is_file() for file in included)
    captions = (built / "figures/fig_qual_captions.tex").read_text()
    assert rf"\textbf{{{method_title(SYNC)}:}}" in captions
    assert rf"\textbf{{{method_title(MAIN)}:}}" in captions and r"\textbf{GT:}" in captions
    assert r"\unsupported{cup}" in captions and r"\providecommand{\unsupported}" in captions
    assert r"\underline" not in captions  # a rule at a fixed depth, no package of the paper


def test_a_crop_has_the_size_of_its_figure_and_is_a_jpeg(built: Path) -> None:
    sizes = {
        "qual_test*.jpg": (540, 405),
        "qual_sel*.jpg": (540, 405),
        "qual_pair*.jpg": (288, 288),
        "qual_multi*.jpg": (288, 288),
        "qual_spair*.jpg": (288, 288),
        "tz_*.jpg": (384, 384),
    }
    for pattern, size in sizes.items():
        files = sorted((built / "figures").glob(pattern))
        assert files, pattern
        for file in files:
            data = file.read_bytes()
            assert data[:2] == b"\xff\xd8" and Image.open(io.BytesIO(data)).size == size


def test_every_crop_has_at_least_320_pixels_per_printed_inch_and_the_log_names_the_upsampled(
    built: Path,
) -> None:
    logged = {}
    for log in sorted((built / "figures").glob("crops_*.csv")):
        for row in csv_rows(log):
            logged[row["file"]] = row
    files = {f"figures/{path.name}" for path in (built / "figures").glob("*.jpg")}
    assert set(logged) == files
    for name, row in logged.items():
        width = Image.open(built / name).size[0]
        assert row["written_px"] == width and row["dpi"] >= 320
        assert row["dpi"] == pytest.approx(width / row["printed_in"], abs=0.06)
        assert (row["upsampled"] == "True") == (row["source_px"] < width)
    assert {row["printed_in"] for row in logged.values()} == {1.66, 0.87, 0.83, 0.75, 0.48}
    assert all(row["upsampled"] == "True" for row in logged.values())  # the fake pictures are tiny


def test_the_training_pairs_fragment_frames_own_pictures_green_and_related_ones_grey(
    built: Path,
) -> None:
    text = (built / "figures/fig_qual_multi.tex").read_text()
    assert text.count(r"\textit{") == text.count(r"\begin{minipage}[t]{\columnwidth}") > 1
    assert text.count(r"\noindent") == text.count(r"\textit{")  # one caption of four to a row
    assert (
        r"\fcolorbox{ourgreen!80!black}{white}" in text and r"\fcolorbox{black!30}{white}" in text
    )
    assert r"\setlength{\fboxrule}{1pt}" in text and r"\setlength{\fboxrule}{0.4pt}" in text
    assert "0.83in" in text and r"\hspace{0.05in}" in text and r"\vspace{16pt}" in text
    assert "font" not in text and "footnotesize" not in text and "tikz" not in text.lower()


def _pair_example(count: int) -> dict:
    return {"text": "a caption", "pictures": [("own", "SD")] + [("related", "FLUX")] * (count - 1)}


def test_two_captions_of_at_most_two_pictures_share_a_row_and_the_order_is_kept() -> None:
    text = pairs_fragment([_pair_example(k) for k in (2, 1, 4, 2, 3, 5)], "m")
    rows = text.split("\n\n" + r"\vspace{16pt}" + "\n")
    assert [row.count(r"\textit{") for row in rows] == [2, 1, 1, 1, 1]
    assert all(row.startswith(r"\noindent\begin{minipage}") for row in rows)
    assert rows[0].count(r"\begin{minipage}[b]{1.71in}") == 2
    assert r"\begin{minipage}[b]{1.71in}" in rows[2] and "[t]{\\columnwidth}" in rows[3]
    files = [
        line.split("{figures/")[1].split("}")[0]
        for line in text.splitlines()
        if "{figures/" in line
    ]
    assert files[:3] == ["m0_0.jpg", "m0_1.jpg", "m1_0.jpg"] and files[-1] == "m5_4.jpg"
    assert rows[4].count("{0.66in}") == 5 and r"\hspace{0.045in}" in rows[4]
    assert "0.66in" not in "".join(rows[:4]) and r"\hfill" not in text


def test_a_caption_of_more_pictures_than_a_row_holds_is_an_error() -> None:
    with pytest.raises(ValueError, match="6 pictures"):
        pairs_fragment([_pair_example(6)], "m")


def test_the_crops_are_named_for_the_role_and_the_kind_of_the_picture(built: Path) -> None:
    names = {path.name for path in (built / "figures").glob("tz_*.jpg")}
    assert names == {
        "tz_own_sd.jpg",
        "tz_own_flux.jpg",
        "tz_rel1_sd.jpg",
        "tz_rel2_sd.jpg",
        "tz_rel3_flux.jpg",
        "tz_sync_sd.jpg",
        "tz_reused_sd.jpg",
    }
    assert {path.name for path in (built / "figures").glob("qual_pair*.jpg")} == {
        f"qual_pair{k}_{kind}.jpg" for k in range(3) for kind in ("sd", "flux")
    }
    assert len(list((built / "figures").glob("qual_multi0_*.jpg"))) >= 2


def test_the_manifest_names_the_hash_of_every_picture_a_figure_opened(
    written: tuple[Path, Study], built: Path
) -> None:
    manifest = json.loads((built / "manifest.json").read_text())
    for name in ("examples", "fig_teaser", "fig_qual_captions"):
        files = manifest["outputs"][name]["inputs"]
        pictures = [path for path in files if path.startswith("data/raw/")]
        assert pictures, name
        for path in pictures:
            assert files[path] == hashlib.sha256((written[0] / path).read_bytes()).hexdigest()
    assert "data/raw/pool_coco/000017.jpg" in manifest["outputs"]["fig_teaser"]["inputs"]
    assert "examples.csv" in manifest["outputs"]["examples"]["files"]


# ---- the inputs --------------------------------------------------------------------------------


def with_examples(fresh, change) -> tuple[Path, Study, Path]:
    document = copy.deepcopy(fake.examples_document())
    change(document["figures"])
    root, study, inputs = fresh(smoke=False)
    (inputs / "examples.json").write_text(json.dumps(document), encoding="utf-8")
    return root, study, inputs


def test_a_pool_smaller_than_the_count_is_an_error(fresh) -> None:
    def change(figures):
        figures["qualitative_captions"]["rule"]["count"] = 13

    root, study, inputs = with_examples(fresh, change)
    with pytest.raises(BadInputError, match="draws 13 from a pool of 12"):
        build_report(study, inputs, root / "out")


def test_an_image_the_split_does_not_hold_is_an_error(fresh) -> None:
    def change(figures):
        figures["qualitative_selected"]["ids"][1]["image_id"] = "image:absent"

    root, study, inputs = with_examples(fresh, change)
    with pytest.raises(BadInputError, match="has no image"):
        build_report(study, inputs, root / "out")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.pop("qualitative_rerendered"), "are missing"),
        (lambda f: f["qualitative_selected"].pop("filters"), "filters"),
        (
            lambda f: f["qualitative_selected"]["ids"].append(f["qualitative_selected"]["ids"][0]),
            "twice",
        ),
        (
            lambda f: (
                f["qualitative_selected"]["ids"][0].update(caption_row=1)
                or f["qualitative_selected"]["ids"][0].pop("image_id")
            ),
            "image_id",
        ),
        (lambda f: f["qualitative_captions"]["rule"]["filters"].update(color="red"), "not known"),
        (lambda f: f["qualitative_captions"]["rule"]["filters"].pop("fit_seed"), "missing"),
        (lambda f: f["qualitative_captions"]["rule"]["filters"].update(exclude="x"), "not known"),
        (lambda f: f["qualitative_selected"]["ids"][0].update(colour="red"), "keys"),
        (lambda f: f["qualitative_selected"]["ids"][0].update(failure="yes"), "failure"),
        (lambda f: f["qualitative_selected"]["ids"][0].update(reference_word="zebra"), "no refer"),
        (
            lambda f: f["qualitative_rerendered"]["rule"]["filters"].update(captions="all"),
            "captions",
        ),
        (lambda f: f["qualitative_captions"]["rule"]["filters"].update(arms=["x"]), "not trained"),
        (lambda f: f["qualitative_selected"]["filters"].update(cider_margin=1.5), "whole number"),
        (
            lambda f: f["qualitative_captions"]["rule"]["filters"].update(cider_margin=0),
            "not known",
        ),
        # images 4 and 9 are 30 points apart in every seed (a win, a failure), image 0 is a tie
        (lambda f: f["qualitative_selected"]["filters"].update(cider_margin=1), "margin of 1"),
        (lambda f: f["qualitative_selected"]["ids"][2].pop("failure"), "a win by a CIDEr margin"),
        (
            lambda f: f["qualitative_training_pairs_sources"]["rule"]["filters"].update(
                sources=["coco", "coco"]
            ),
            "distinct caption sources",
        ),
        (
            lambda f: f["qualitative_training_pairs_sources"]["rule"]["filters"].update(
                sources=["coco", "imagenet"]
            ),
            "no caption sources of the paper",
        ),
        (
            lambda f: f["qualitative_training_pairs_sources"]["rule"]["filters"].pop("sources"),
            "missing",
        ),
        (
            lambda f: f["qualitative_training_pairs"]["rule"]["filters"].update(sources=["coco"]),
            "not known",
        ),
    ],
)
def test_a_figure_that_is_not_the_registered_shape_is_refused(fresh, change, message) -> None:
    root, study, inputs = with_examples(fresh, change)
    with pytest.raises(BadInputError, match=message):
        build_report(study, inputs, root / "out")


def test_the_picks_are_the_rules_of_the_registered_file() -> None:
    picks = examples_rules.picks(fake.examples_document(), "examples.json")
    assert picks.teaser == fake.TEASER_ROW
    assert picks.captions.arms == (SYNC, MAIN) and picks.captions.marks
    assert picks.selected.images == examples_rules.Named(
        tuple(f"coco{i}" for i in fake.SELECTED_IMAGES),
        tuple(word for _, word, _ in fake.SELECTED),
        tuple(failure for _, _, failure in fake.SELECTED),
        fake.NAMED_MARGIN_POINTS,
    )
    assert isinstance(picks.captions.images, examples_rules.Drawn)
    assert (picks.training_pairs.pool, picks.rerendered.pool) == (
        examples_rules.RELATED_PICTURE,
        examples_rules.IN_RENDER_SET,
    )
    sources = picks.training_pairs_sources
    assert sources.sources == SOURCES and sources.pool == examples_rules.RELATED_PICTURE
    assert (sources.seed, sources.count, picks.training_pairs.sources) == (1, 2, ())


def test_a_caption_is_printed_as_a_sentence() -> None:
    """A tokenised caption loses the space before its punctuation; the first letter is capitalised,
    a full stop ends it once, LaTeX characters are escaped and a span is red."""
    assert caption_tex("crowd watching a catch .") == "Crowd watching a catch."
    assert caption_tex("steps . woman , resting") == "Steps. woman, resting."
    assert caption_tex("a 50% sale") == r"A 50\% sale."
    assert caption_tex("a red bus", [(2, 5)]) == r"A \unsupported{red} bus."
