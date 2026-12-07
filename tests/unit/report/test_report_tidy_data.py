"""The tidy tables of the data of the report (pairs, views, use, exposure, selection) on the
synthetic study."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from caption_curation.registry import MAIN_METHOD
from caption_curation.report import (
    tidy_data,
    tidy_selection,
    tidy_views,
)
from caption_curation.report.errors import (
    BadInputError,
    MismatchedSelectionError,
)
from caption_curation.report.outputs import BuildContext
from caption_curation.report.read import Records
from fakes.report_tidy import table, where

FULL = "repair_all"
SYNC_PAIRS = "02_features_assignment/methods/sync/pairs.npz"


# ---- the data -----------------------------------------------------------------------------------


def test_the_pairs_of_the_baselines_and_the_arms_have_one_set_of_columns(records: Records) -> None:
    rows = table(tidy_data.pairs, records, "pairs")
    sync, ours = (
        where(rows, profile="coco", arm="sync")[0],
        where(rows, profile="coco", arm=MAIN_METHOD)[0],
    )
    listed = np.load(records.study.profile("coco").directory / SYNC_PAIRS)["caption_row"]
    assert sync["kept_captions"] == len(set(listed.tolist())) and sync["pairs_per_caption"] == 1.0
    assert sync["render_pair_share"] == 0.0 and sync["reuse_weight"] is None
    assert ours["pairs_per_caption"] == pytest.approx(ours["pairs"] / ours["kept_captions"])
    assert ours["other_pictures_per_caption"] == 3 and ours["reuse_weight"] == 0.036
    assert {row["arm"] for row in where(rows, profile="cc3m")} == {"sync", "pcmnet", MAIN_METHOD}


def test_the_images_per_caption_are_distinct_and_the_long_sample_share_comes_from_the_exposure(
    records: Records,
) -> None:
    rows = table(tidy_data.pairs, records, "pairs")
    exposure = table(tidy_data.exposure, records, "exposure")
    for arm in ("sync", MAIN_METHOD, "repair_one_image"):
        (found,) = where(rows, profile="coco", arm=arm)
        groups = where(exposure, profile="coco", arm=arm)
        share = sum(g["pictures_per_caption"] * g["long_captions"] for g in groups) / sum(
            g["samples"] for g in groups
        )
        assert found["long_sample_share"] == pytest.approx(share), arm
    (ours,) = where(rows, profile="coco", arm=MAIN_METHOD)
    (one,) = where(rows, profile="coco", arm="repair_one_image")
    assert ours["images_per_caption"] == pytest.approx(ours["pairs_per_caption"])
    # the control arm repeats the pair of a caption: its pairs per caption are not its images
    assert one["images_per_caption"] == 1.0 and one["pairs_per_caption"] > 1.0


def test_the_baselines_count_their_kept_captions_from_the_pairs_record(fresh) -> None:
    """Two pairs per caption: the kept captions are the distinct captions, not the pairs."""
    _, study, inputs = fresh()
    path = study.profile("coco").directory / SYNC_PAIRS
    columns = dict(np.load(path))
    listed = len(columns["caption_row"])
    columns["caption_row"] = np.arange(len(columns["caption_row"])) // 2
    np.savez(path, **columns)
    (sync,) = where(
        table(tidy_data.pairs, Records(study, inputs), "pairs"), profile="coco", arm="sync"
    )
    assert sync["kept_captions"] == listed // 2 and sync["pairs_per_caption"] == 2.0


def test_the_mean_round_trip_score_is_the_mean_of_the_pair_scores_and_empty_without_one(
    records: Records,
) -> None:
    rows = where(table(tidy_data.pairs, records, "pairs"), profile="coco")
    directory = records.study.profile("coco").directory
    sync = np.load(directory / "02_features_assignment/methods/sync/pairs.npz")["score"]
    ours = np.load(directory / f"04_pairing/{MAIN_METHOD}/pairs.npz")["score"]
    assert where(rows, arm="sync")[0]["mean_score"] == pytest.approx(float(sync.mean()))
    assert where(rows, arm=MAIN_METHOD)[0]["mean_score"] == pytest.approx(float(ours.mean()))
    assert where(rows, arm="pcmnet")[0]["mean_score"] is None  # some pair has no score
    assert tidy_data._mean_score({"score": np.array([0.5, np.nan])}) is None


def unit(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype(np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_the_similarity_of_the_images_and_captions_of_a_caption_is_counted_by_kind(
    records: Records,
) -> None:
    profile = records.study.profile("coco")
    found = table(tidy_views.view_similarity, records, "view_similarity")
    assert {(row["profile"], row["arm"]) for row in found} == {
        (source, arm) for source in ("coco", "flickr30k", "cc3m", "ss1m") for arm in (MAIN_METHOD,)
    } | {("coco", "repair_sd14")}
    assert sorted(row["kind"] for row in where(found, profile="flickr30k")) == sorted(
        kind for kind in tidy_views.KINDS if kind != tidy_views.REDRAWN
    )
    directory = profile.directory
    pairs = np.load(directory / f"04_pairing/{MAIN_METHOD}/pairs.npz")
    renders = np.load(directory / f"04_pairing/{MAIN_METHOD}/renders.npz")
    pool = np.load(directory / "02_features_assignment/features/siglip_image.npy")
    arm_store = directory / f"04_pairing/{MAIN_METHOD}/features"
    made = np.load(arm_store / "siglip_image.npy")[np.load(arm_store / "row_map.npy")]
    vectors = unit(np.concatenate([pool, made]))
    text = unit(np.load(directory / "02_features_assignment/features/sbert_text.npy"))
    counts = {kind: [0, 0.0] for kind in tidy_views.KINDS}
    by_caption: dict[int, list[int]] = {}
    for position, caption in enumerate(pairs["caption_row"].tolist()):
        by_caption.setdefault(caption, []).append(position)
    for positions in by_caption.values():
        for a, b in itertools.combinations(positions, 2):
            owned = int(pairs["role"][a] == 1) + int(pairs["role"][b] == 1)
            kind = (tidy_views.RELATED_RELATED, tidy_views.OWN_RELATED, tidy_views.OWN_OWN)[owned]
            similarity = float(vectors[pairs["image_row"][a]] @ vectors[pairs["image_row"][b]])
            kinds = [kind]
            if owned == 1:
                generators = int(pairs["origin"][a]) + int(pairs["origin"][b])
                kinds.append(
                    (
                        tidy_views.OWN_RELATED_SD,
                        tidy_views.OWN_RELATED_MIXED,
                        tidy_views.OWN_RELATED_FLUX,
                    )[generators]
                )
            for each in kinds:
                counts[each][0] += 1
                counts[each][1] += similarity
    total = len(vectors)
    counts[tidy_views.UNRELATED] = [
        total,
        sum(float(vectors[i] @ vectors[(i + total // 2) % total]) for i in range(total)),
    ]
    counts[tidy_views.RENDERED_ORIGINAL] = [
        len(renders["caption_row"]),
        sum(
            float(vectors[c] @ vectors[i])
            for c, i in zip(renders["caption_row"], renders["image_row"], strict=True)
        ),
    ]
    source = {
        int(i): int(c) for i, c in zip(renders["image_row"], renders["caption_row"], strict=True)
    }
    related = np.flatnonzero(pairs["role"] == 2)
    counts[tidy_views.CAPTION_RELATED] = [
        len(related),
        sum(
            float(
                text[pairs["caption_row"][p]]
                @ text[source.get(int(pairs["image_row"][p]), int(pairs["image_row"][p]))]
            )
            for p in related
        ),
    ]
    draw = np.random.default_rng(tidy_views.RANDOM_SEED).integers(
        0, len(pool), size=(2, tidy_views.RANDOM_PAIRS)
    )
    counts[tidy_views.CAPTION_RANDOM] = [
        tidy_views.RANDOM_PAIRS,
        float(np.einsum("nd,nd->n", text[draw[0]], text[draw[1]]).sum()),
    ]
    for row in where(found, profile="coco", arm=MAIN_METHOD):
        number, summed = counts[row["kind"]]
        assert row["image_pairs"] == number > 0, row["kind"]
        assert row["mean_similarity"] == pytest.approx(summed / number, abs=1e-5), row["kind"]
    assert counts[tidy_views.OWN_RELATED][0] == sum(
        counts[kind][0]
        for kind in (
            tidy_views.OWN_RELATED_SD,
            tidy_views.OWN_RELATED_MIXED,
            tidy_views.OWN_RELATED_FLUX,
        )
    )
    (redrawn,) = where(found, kind=tidy_views.REDRAWN)
    assert redrawn["profile"] == "coco" and redrawn["arm"] == "repair_sd14"
    redraw = np.load(directory / "04_pairing/repair_sd14/renders.npz")
    store = directory / "04_pairing/repair_sd14/features"
    drawn = np.load(store / "siglip_image.npy")[np.load(store / "row_map.npy")]
    everything = unit(np.concatenate([pool, drawn]))
    assert redrawn["image_pairs"] == len(redraw["caption_row"])
    assert redrawn["mean_similarity"] == pytest.approx(
        np.mean(
            [
                everything[c] @ everything[i]
                for c, i in zip(redraw["caption_row"], redraw["image_row"], strict=True)
            ]
        ),
        abs=1e-5,
    )


def test_a_pair_list_that_scatters_the_pairs_of_a_caption_is_refused(fresh) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"04_pairing/{MAIN_METHOD}/pairs.npz"
    columns = dict(np.load(path))
    order = np.argsort(columns["image_row"], kind="stable")
    np.savez(path, **{name: column[order] for name, column in columns.items()})
    with pytest.raises(BadInputError, match="more than one place"):
        tidy_views.view_similarity(BuildContext(Records(study, inputs)))


def test_the_image_use_is_the_histogram_as_counts_and_shares(records: Records) -> None:
    rows = where(table(tidy_data.image_use, records, "image_use"), profile="coco", arm="sync")
    histogram = np.load(
        records.study.profile("coco").directory / "02_features_assignment/metrics/sync.npz"
    )["reuse_histogram"]
    assert [row["images"] for row in rows] == histogram.tolist()
    pairs = sum(k * n for k, n in enumerate(histogram))
    assert rows[0]["share_of_pairs_at_least_k"] == 1.0 and rows[0]["pairs_at_least_k"] == pairs
    last = len(histogram) - 1
    assert rows[last]["pairs_at_least_k"] == last * histogram[last]
    shares = [row["share_of_pairs_at_least_k"] for row in rows]
    assert shares == sorted(shares, reverse=True)


def test_the_exposure_joins_the_baselines_and_the_arms(records: Records) -> None:
    rows = table(tidy_data.exposure, records, "exposure")
    assert [
        row["pictures_per_caption"] for row in where(rows, profile="coco", arm=MAIN_METHOD)
    ] == [1, 2, 3, 4, 5]
    (sync,) = where(rows, profile="coco", arm="sync")
    assert sync["share_of_samples"] == 1.0 and "method" not in sync


def test_the_images_of_a_benchmark_and_of_its_subsets_are_counted(records: Records) -> None:
    rows = table(tidy_data.benchmarks, records, "benchmarks")
    (nocaps,) = where(rows, profile="coco", benchmark="nocaps")
    assert (nocaps["images"], nocaps["images_in"], nocaps["images_near"], nocaps["images_out"]) == (
        12,
        3,
        6,
        3,
    )
    assert where(rows, profile="cc3m")[0]["benchmark"] == "coco"


def test_the_selection_has_a_row_per_group_and_the_fit_of_the_profile(records: Records) -> None:
    rows = table(tidy_selection.selection, records, "selection")
    ours = where(rows, profile="coco", arm=MAIN_METHOD)
    assert [row["group"] for row in ours] == ["all", "pilot", "poor_match", "long_captions"]
    assert {row["pilot_size"] for row in ours} == {100} and {row["features"] for row in ours} == {
        101
    }
    assert {row["out_of_pilot_r2"] for row in ours} == {0.56} and ours[0]["recipe_share"] == 0.4
    random = where(rows, profile="coco", arm="repair_random")
    assert [row["group"] for row in random] == ["all"] and random[0][
        "long_caption_min_words"
    ] is None
    other = where(rows, profile="cc3m")  # a source without the every-caption arm has no analysis
    assert {row["arm"] for row in other} == {MAIN_METHOD}
    assert {row["out_of_pilot_r2"] for row in other} == {None}


def test_the_orderings_curve_and_histogram_are_the_analysis_of_the_every_caption_arm(
    records: Records,
) -> None:
    orderings = table(tidy_selection.orderings, records, "orderings")
    assert orderings[0]["ordering"] == "all" and orderings[0]["arm"] == FULL
    assert [row["ordering"] for row in orderings[1:]] == list(
        __import__("caption_curation.selection.analysis", fromlist=["ORDERINGS"]).ORDERINGS
    )
    assert {row["set"] for row in table(tidy_selection.gain_hist, records, "gain_hist")} == {
        "all",
        "selected",
    }


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("repair_sha256", "z" * 64, MismatchedSelectionError),
        ("order_sha256", "z" * 64, MismatchedSelectionError),
        ("seed", 1, BadInputError),
        ("draws", 3, BadInputError),
    ],
)
def test_an_analysis_of_another_set_or_made_with_other_constants_is_refused(
    fresh, field: str, value, error
) -> None:
    _, study, inputs = fresh()
    path = study.profile("coco").directory / f"04_pairing/{FULL}/metrics/selection_analysis.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(error):
        table(tidy_selection.selection, Records(study, inputs), "selection")
