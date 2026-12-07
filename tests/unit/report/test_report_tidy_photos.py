"""The captions of one photograph (``same_photo``) and the related pairs by flow
(``related_flows``) on the synthetic study, recomputed from the raw files by plain numpy and json
code that shares nothing with the report but the reading of the sentence vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.data.feature_store import FeatureStore
from caption_curation.report.errors import BadInputError, ChangedFileError
from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records
from caption_curation.report.study import Study
from caption_curation.report.tidy_flows import related_flows
from caption_curation.report.tidy_photos import (
    PHOTOS,
    SAMPLE_PAIRS,
    SAMPLE_SEED,
    same_photo,
)
from fakes.report_records import CAPTIONS
from fakes.report_tree.source import UNMATCHED


def _pairs(study: Study, arm: str, source: str = "coco") -> dict[str, np.ndarray]:
    directory = study.profile(source).directory
    return dict(np.load(directory / "04_pairing" / arm / "pairs.npz"))


def _rows(table: list[dict], **where) -> dict:
    found = [row for row in table if all(row[key] == value for key, value in where.items())]
    assert len(found) == 1, where
    return found[0]


def test_the_related_pairs_are_split_by_the_first_control_that_holds_them(written, records) -> None:
    _, study = written
    rows = related_flows(BuildContext(records)).tables["related_flows"]
    main = _pairs(study, "repair")
    related = main["role"] == 2
    keys = list(
        zip(main["caption_row"][related].tolist(), main["image_row"][related].tolist(), strict=True)
    )
    scores = main["score"][related].astype(float)
    held = []
    for arm in ("repair_related1", "repair_related2"):
        pairs = _pairs(study, arm)
        mask = pairs["role"] == 2
        held.append(
            set(
                zip(
                    pairs["caption_row"][mask].tolist(),
                    pairs["image_row"][mask].tolist(),
                    strict=True,
                )
            )
        )
    flow = [1 if key in held[0] else 2 if key in held[1] else 3 for key in keys]
    for number in (1, 2, 3):
        chosen = [score for score, f in zip(scores, flow, strict=True) if f == number]
        row = _rows(rows, flow=number)
        assert row["pairs"] == len(chosen) > 0
        assert row["mean_score"] == pytest.approx(float(np.mean(chosen)))
    assert sum(row["pairs"] for row in rows) == int(related.sum())


def test_a_control_with_a_related_pair_the_main_arm_lacks_is_refused(fresh) -> None:
    _root, study, inputs = fresh()
    path = study.profile("coco").directory / "04_pairing/repair_related1/pairs.npz"
    pairs = dict(np.load(path))
    pairs["image_row"] = pairs["image_row"].copy()
    pairs["image_row"][np.flatnonzero(pairs["role"] == 2)[0]] = 3  # a picture repair never pairs
    np.savez(path, **pairs)
    with pytest.raises(BadInputError, match="related pairs"):
        related_flows(BuildContext(Records(study, inputs)))


def _photo_of_caption(root: Path, name: str) -> dict[str, set[int]]:
    release = json.loads((root / f"data/raw/coco_karpathy/dataset_{name}.json").read_text())
    found: dict[str, set[int]] = {}
    for image in release["images"]:
        if image["split"] in ("train", "restval"):
            photo = image.get("cocoid", image["imgid"])
            for sentence in image["sentences"]:
                text = sentence["raw"].lower().removesuffix(".")
                found.setdefault(text, set()).add(photo)
    return found


def test_the_captions_of_one_photograph_are_matched_and_measured(written, records) -> None:
    root, study = written
    rows = same_photo(BuildContext(records)).tables["same_photo"]
    assert {row["profile"] for row in rows} == {"coco", "flickr30k"}  # CC3M, SS1M: none
    for source in ("coco", "flickr30k"):
        directory = study.profile(source).directory
        texts = [
            json.loads(line)["text"]
            for line in (directory / "01_prepare/tables/captions.jsonl").read_text().splitlines()
        ]
        by_text = _photo_of_caption(root, source)
        photos = [by_text.get(text) for text in texts]
        matched = _rows(rows, profile=source, measure="matched")
        assert matched["value"] == pytest.approx(1 - (CAPTIONS // UNMATCHED) / CAPTIONS)
        main = _pairs(study, "repair", source)
        renders = dict(np.load(directory / "04_pairing/repair/renders.npz"))
        drawn_from = dict(
            zip(renders["image_row"].tolist(), renders["caption_row"].tolist(), strict=True)
        )
        related = np.flatnonzero(main["role"] == 2)
        chosen = np.random.default_rng(SAMPLE_SEED).choice(
            related, min(SAMPLE_PAIRS, len(related)), replace=False
        )
        both = same = 0
        for index in chosen:
            image = int(main["image_row"][index])
            a = photos[int(main["caption_row"][index])]
            b = photos[drawn_from.get(image, image)]
            if a and b:
                both += 1
                same += bool(a & b)
        share = _rows(rows, profile=source, measure="related_same_photo")
        assert share["base"] == both > 0 and share["value"] == pytest.approx(same / both)
        groups: dict[int, list[int]] = {}
        for row, found in enumerate(photos):
            if found and len(found) == 1:
                groups.setdefault(next(iter(found)), []).append(row)
        firsts = np.array([rows_[:2] for rows_ in groups.values() if len(rows_) >= 2][:PHOTOS])
        store = FeatureStore.open(directory / "02_features_assignment/features")["sbert_text"]
        a = store.take(firsts[:, 0]).astype(np.float64)
        b = store.take(firsts[:, 1]).astype(np.float64)
        cosine = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        similarity = _rows(rows, profile=source, measure="caption_similarity")
        assert similarity["base"] == len(firsts)
        assert similarity["value"] == pytest.approx(float(cosine.mean()), abs=1e-3)


def test_a_release_that_changed_since_stage_01_is_refused(fresh) -> None:
    root, study, inputs = fresh()
    release = root / "data/raw/coco_karpathy/dataset_coco.json"
    release.write_text(release.read_text().replace("scene 1", "scene one", 1))
    with pytest.raises(ChangedFileError):
        same_photo(BuildContext(Records(study, inputs)))
