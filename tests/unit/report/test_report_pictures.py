"""The module that opens picture files, the record readers it stands on (rows of a table,
the predictions of a chosen window) and the words the caption figures mark."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from caption_curation.report.build import build_report
from caption_curation.report.errors import (
    BadInputError,
    ChangedFileError,
    MissingPictureError,
    MissingRecordError,
)
from caption_curation.report.examples_marks import marked_spans
from caption_curation.report.pictures import Pictures, crop, file_suffix, jpeg, read_image
from caption_curation.report.read import Records
from caption_curation.report.study import Study
from fakes import report_pictures as fake
from fakes.report_tree import CAPTIONS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ramp(width: int, height: int) -> Image.Image:
    """A picture whose red channel is the column and whose green channel is the row."""
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack([columns, rows, np.zeros_like(columns)], axis=-1).astype(np.uint8)
    return Image.fromarray(pixels)


# ---- the crop ----------------------------------------------------------------------------------


def test_a_wide_picture_is_cut_at_both_sides_to_the_aspect_and_not_stretched() -> None:
    cut = crop(ramp(24, 16), 1.0, 16)
    pixels = np.asarray(cut)
    assert cut.size == (16, 16)
    assert pixels[0, 0, 0] == 4 and pixels[0, -1, 0] == 19  # columns 4..19 of 24
    assert (pixels[:, 0, 1] == np.arange(16)).all()  # every row, undistorted


def test_a_tall_picture_is_cut_at_the_top_and_the_bottom() -> None:
    cut = crop(ramp(12, 16), 1.0, 12)
    pixels = np.asarray(cut)
    assert cut.size == (12, 12)
    assert pixels[0, 0, 1] == 2 and pixels[-1, 0, 1] == 13  # rows 2..13 of 16
    assert (pixels[0, :, 0] == np.arange(12)).all()


def test_the_crop_to_four_thirds_has_the_asked_width_and_height() -> None:
    assert crop(ramp(24, 16), 4 / 3, 480).size == (480, 360)
    assert crop(ramp(12, 16), 4 / 3, 40).size == (40, 30)
    assert file_suffix("SD1.4") == "sd14" and file_suffix("FLUX") == "flux"


def test_a_crop_is_written_as_a_jpeg_that_decodes() -> None:
    data = jpeg(crop(ramp(24, 16), 1.0, 16))
    assert data[:2] == b"\xff\xd8"
    assert Image.open(io.BytesIO(data)).size == (16, 16)


# ---- a picture is checked against its record ---------------------------------------------------


def test_a_picture_is_opened_through_its_record_and_its_hash_joins_the_manifest(
    written: tuple[Path, Study], records: Records
) -> None:
    root, study = written
    pool = Pictures(records, study.profile("coco")).pool([17, 3])
    assert set(pool) == {3, 17} and pool[17].kind == "SD"
    assert pool[17].file == "data/raw/pool_coco/000017.jpg"
    assert pool[17].sha256 == sha(root / pool[17].file) == records.reads[pool[17].file]


def test_a_picture_that_is_not_the_one_its_record_names_is_refused_with_the_repair(
    fresh,
) -> None:
    root, study, inputs = fresh()
    records = Records(study, inputs)
    path = root / "data/raw/pool_coco/000017.jpg"
    path.write_bytes(fake.jpeg_bytes("pool", 18))
    with pytest.raises(ChangedFileError, match=r"(?s)01_prepare/tables/images.*Repair:"):
        Pictures(records, study.profile("coco")).pool([17])


def test_a_missing_picture_is_a_typed_error_that_names_the_file(fresh) -> None:
    root, study, inputs = fresh()
    (root / "data/raw/pool_coco/000017.jpg").unlink()
    with pytest.raises(MissingPictureError, match=r"000017\.jpg"):
        Pictures(Records(study, inputs), study.profile("coco")).pool([17])


def test_a_corrupted_file_of_the_render_bank_stops_the_build(fresh) -> None:
    root, study, inputs = fresh(smoke=False)
    bank = root / "data/raw/synthimgcap_coco_flux4b/images/000/000017.jpg"  # the teaser's render
    bank.write_bytes(bank.read_bytes()[:-9] + b"corrupted")
    with pytest.raises(ChangedFileError, match="04_pairing/repair/renders"):
        build_report(study, inputs, root / "out")


def test_a_render_is_the_file_of_its_caption_in_the_bank_the_arms_summary_names(
    written: tuple[Path, Study], records: Records
) -> None:
    root, study = written
    arm = Pictures(records, study.profile("coco")).arm("repair")
    rendered = fake.render_set("repair", 0.4)
    assert arm.pool_size == CAPTIONS and arm.label == "FLUX"
    assert (arm.render_rows == rendered).all() and len(arm.render_rows) == 400
    row = int(rendered[5])
    assert arm.position(row) == 5 and arm.position(int(row) + 1000) is None
    picture = arm.renders([row])[row]
    assert picture.file == f"data/raw/synthimgcap_coco_flux4b/images/000/{row:06d}.jpg"
    assert picture.sha256 == sha(root / picture.file) and picture.kind == "FLUX"
    # a union image row below the pool is a pool picture, above it a position of the render set
    shown = arm.of_image_rows([row, CAPTIONS + 5, CAPTIONS + 0])
    assert shown[row].kind == "SD" and shown[CAPTIONS + 5] == picture
    assert shown[CAPTIONS].file.endswith(f"{int(rendered[0]):06d}.jpg")
    with pytest.raises(BadInputError, match="union pool"):
        arm.of_image_rows([CAPTIONS + 400])
    with pytest.raises(BadInputError, match="no render of the caption"):
        arm.renders([next(r for r in range(CAPTIONS) if r not in set(rendered.tolist()))])


def test_the_pictures_of_the_test_split_are_not_those_of_the_validation_split(
    written: tuple[Path, Study], records: Records
) -> None:
    pictures = Pictures(records, written[1].profile("coco"))
    test = pictures.test("coco", "test", ["coco3"])["coco3"]
    assert test.kind == "test" and test.file == "data/raw/coco_test/coco3.jpg"
    other = pictures.test("coco", "validation", [fake.validation_ids()[3]])
    assert next(iter(other.values())).file == "data/raw/coco_validation/coco-val3.jpg"
    with pytest.raises(BadInputError, match="has no image"):
        pictures.test("coco", "test", ["coco99"])


def test_read_image_checks_the_hash_before_it_opens_the_picture(
    written: tuple[Path, Study], records: Records
) -> None:
    file = "data/raw/pool_coco/000004.jpg"
    image = read_image(records, file, sha(written[0] / file), record="x")
    assert image.mode == "RGB" and image.size == fake.SIZE["pool"]
    with pytest.raises(ChangedFileError):
        read_image(records, file, "0" * 64, record="x")


# ---- records read by row and by window ---------------------------------------------------------


def test_some_rows_of_a_large_table_are_read_by_their_line(
    written: tuple[Path, Study], records: Records
) -> None:
    profile = written[1].profile("coco")
    found = records.rows(profile, "captions", [999, 3, 3])
    assert set(found) == {3, 999} and found[3]["text"] == fake.caption_text(3)
    assert records.rows(profile, "captions", []) == {}
    with pytest.raises(BadInputError, match="has no row"):
        records.rows(profile, "captions", [CAPTIONS])


def test_a_missing_image_table_names_the_stage_that_writes_it(fresh) -> None:
    _, study, inputs = fresh()
    profile = study.profile("flickr30k")
    (profile.directory / "01_prepare/tables/images.jsonl").unlink()
    with pytest.raises(MissingRecordError, match="--stage prepare"):
        Records(study, inputs).rows(profile, "images", [0])


def test_the_predictions_are_those_of_the_window_the_reading_names(
    written: tuple[Path, Study], records: Records
) -> None:
    profile = written[1].profile("coco")
    found = records.predictions(profile, "pcmnet", "sync", 1235, "coco")
    ids = [f"coco{i}" for i in range(12)]
    assert found == dict(zip(ids, fake.predictions("sync", 1235, ids), strict=True))
    assert found != records.predictions(profile, "pcmnet", "sync", 1236, "coco")


def test_predictions_that_are_not_the_ones_the_reading_was_scored_from_are_refused(fresh) -> None:
    root, study, inputs = fresh()
    window = json.loads(
        (
            study.profile("coco").directory / "06_evaluation/pcmnet/sync/seed_1235/coco/window.json"
        ).read_text()
    )
    path = root / window["predictions"]
    path.write_text(path.read_text().replace("a dog", "a cat"), encoding="utf-8")
    with pytest.raises(ChangedFileError, match=r"window\.json"):
        Records(study, inputs).predictions(study.profile("coco"), "pcmnet", "sync", 1235, "coco")
    shutil.rmtree(path.parent)
    with pytest.raises(MissingRecordError, match="--stage training"):
        Records(study, inputs).predictions(study.profile("coco"), "pcmnet", "sync", 1235, "coco")


# ---- the words a caption figure marks ----------------------------------------------------------


def test_every_word_that_names_a_hallucinated_object_is_marked_and_no_other() -> None:
    text = "a man and a bus beside another bus with a dog"
    spans = marked_spans(text, ["bus"], ["bus", "dog", "person"], where="x")
    assert [text[a:b] for a, b in spans] == ["bus", "bus"]
    assert marked_spans(text, [], ["bus", "dog", "person"], where="x") == []
    phrase = "a hot dog on a table"
    assert [
        phrase[a:b]
        for a, b in marked_spans(phrase, ["hot dog"], ["dining table", "hot dog"], where="x")
    ] == ["hot dog"]


def test_a_caption_the_chair_record_does_not_describe_is_refused() -> None:
    with pytest.raises(BadInputError, match="different windows"):
        marked_spans("a bus on a road", ["bus"], ["bus", "dog"], where="x")
    with pytest.raises(BadInputError, match="different windows"):
        marked_spans("a bus on a road", ["dog"], ["bus"], where="x")
    with pytest.raises(BadInputError, match="changes its length"):
        marked_spans("İ bus", ["bus"], ["bus"], where="x")
