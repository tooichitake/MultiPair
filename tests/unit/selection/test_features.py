"""The 101 render-free features: group functions on hand-made cases and the assembled table."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from caption_curation.config import SelectionConfig
from caption_curation.retrieval import frontend
from caption_curation.selection import columns as cols
from caption_curation.selection import features as ft
from caption_curation.selection.features import (
    FeatureInputs,
    FeatureTable,
    compute_features,
    feature_names,
    group_names,
)
from caption_curation.selection.pilot import cosine_rows
from caption_curation.utils.integrity import IntegrityError
from fakes.selection_inputs import make_inputs, small_config

# --------------------------------------------------------------------------------------------------
# Names and layout
# --------------------------------------------------------------------------------------------------


def test_the_default_configuration_has_the_101_columns_of_the_selector_without_word_lists() -> None:
    names = feature_names(SelectionConfig())
    assert len(names) == len(set(names)) == 101
    sizes = {group: len(columns) for group, columns in group_names(SelectionConfig()).items()}
    assert sizes == {
        "sd_candidates": 13,
        "own_pictures": 6,
        "sd_flow": 6,
        "hubness": 6,
        "neighbourhood": 3,
        "text": 10,
        "typicality_sbert": 19,
        "typicality_sigtext": 19,
        "typicality_sigimg": 19,
    }
    assert (names[0], names[13], names[19], names[44], names[-1]) == (
        "sd_best_rt",
        "own_sd_rank50",
        "flow_chosen_rank",
        "sbert_near_centroid",
        "sigimg_pc15",
    )


# --------------------------------------------------------------------------------------------------
# Group functions
# --------------------------------------------------------------------------------------------------


def test_sd_candidate_columns_on_a_hand_made_caption() -> None:
    edge = np.array([[0.2, 0.95, 0.7]], np.float32)
    similarity = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]], np.float32)
    columns = cols.sd_candidate_columns(edge, similarity, theta=0.75)
    expected = {
        "sd_best_rt": 0.95,
        "sd_second_rt": 0.7,
        "sd_mean_rt15": np.float32(0.95 + 0.7 + 0.2) / 3,
        "sd_min_rt15": 0.2,
        "sd_n_ge_theta": 1,
        "sd_n_ge_090": 1,
        "sd_n_eq1": 0,
        "sd_best_lt_theta": False,
        "sd_sim_top1": 0.9,
        "sd_sim_15": 0.7,  # the last of the first three (the width of the round-trip list)
        "sd_sim_mean15": 0.8,
        "sd_sim_gap": 0.2,
        "sd_sim_mean50": 0.7,
    }
    assert set(columns) == set(cols.SD_CANDIDATES) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(columns[name], [value], rtol=1e-6, err_msg=name)


def test_own_picture_columns_find_the_captions_own_picture() -> None:
    rows = np.array([0, 1, 2])
    edge = np.array([[0.3, 0.6, 0.1], [0.4, 0.4, 0.4], [0.8, 0.2, 0.2]], np.float32)
    forward = np.array([[5, 0, 7], [8, 9, 10], [2, 3, 4]])
    top50 = np.array([[5, 0, 7, 6, 8], [8, 9, 10, 11, 12], [2, 3, 4, 9, 9]])
    similarity = np.tile(np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32), (3, 1))
    fit_sd = np.array([0.5, 0.1, 0.9], np.float32)
    columns = cols.own_picture_columns(rows, edge, forward, top50, similarity, fit_sd)
    assert set(columns) == set(cols.OWN_PICTURES)
    assert columns["own_sd_rank50"].tolist() == [1.0, 5.0, 0.0]  # absent = the list width
    assert columns["own_sd_in_top15"].tolist() == [True, False, True]
    np.testing.assert_allclose(columns["own_sd_rt"], [0.6, 0.0, 0.8])
    np.testing.assert_allclose(columns["fit_sd_minus_top1"], [0.5 - 0.9, 0.1 - 0.9, 0.0], atol=1e-6)
    np.testing.assert_allclose(columns["fit_sd_minus_mean50"], [-0.2, -0.6, 0.2], atol=1e-6)


def test_flow_columns_count_how_often_pictures_are_used() -> None:
    best = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    image = np.array([1, 1, 0, 3])
    columns = cols.flow_columns(
        best, image, np.array([0, 1, 2, 0], np.int16), np.array([0.5, 0.6, 0.7, 0.6], np.float32)
    )
    assert columns["flow_crowd"].tolist() == [2, 2, 1, 1]
    assert columns["flow_own_pic_uses"].tolist() == [1, 2, 0, 1]
    assert columns["flow_chosen_own"].tolist() == [False, True, False, True]
    np.testing.assert_allclose(columns["flow_loss"], [0.4, 0.2, 0.0, 0.0], atol=1e-6)
    assert columns["flow_chosen_rank"].tolist() == [0, 1, 2, 0]


def test_hubness_columns_on_a_four_caption_corpus() -> None:
    best = np.array(
        [0.9, 0.5, 0.2, 0.8], np.float32
    )  # the 30 % quantile is 0.47: caption 2 is poor
    forward = np.array([[1, 2], [0, 2], [0, 1], [0, 1]])
    reverse = np.array([[0, 1], [0, 2], [3, 3], [1, 1]])
    columns = cols.hubness_columns(best, forward, forward, reverse, SelectionConfig(chunk_rows=3))
    assert columns["n2_caption_hub"].tolist() == [2, 3, 1, 2]
    assert columns["sdpic_indeg15"].tolist() == [3, 3, 2, 0]
    assert columns["sdpic_indeg50"].tolist() == [3, 3, 2, 0]
    np.testing.assert_allclose(columns["sdpic_need15"], [1.5 / 3, 1.1 / 3, 0.6 / 2, 0.0], atol=1e-6)
    assert columns["sdpic_poor15"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert columns["sdpic_poor50"].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_neighbourhood_columns_look_at_the_best_round_trip_of_the_retrieved_captions() -> None:
    best = np.array([0.9, 0.5, 0.2, 0.8], np.float32)
    forward = np.array([[1, 2], [0, 2], [0, 1], [0, 1]])
    columns = cols.neighbourhood_columns(best, forward, theta=0.75)
    np.testing.assert_allclose(columns["nb_best_rt_mean"], [0.35, 0.55, 0.7, 0.7], atol=1e-6)
    np.testing.assert_allclose(columns["nb_best_rt_min"], [0.2, 0.2, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(columns["nb_poor_share"], [1.0, 0.5, 0.5, 0.5])


_TEXTS = ["Two red dogs running on grass", "a dog", "a dog", "A man, with 3 dogs and a cat"]


def test_text_columns_count_lengths_corpus_frequencies_and_duplicates() -> None:
    columns = cols.text_columns(_TEXTS, (0.5, 0.25))
    assert tuple(columns) == cols.TEXT
    assert columns["n_words"].tolist() == [6, 2, 2, 8]
    assert columns["n_chars"].tolist() == [len(t) for t in _TEXTS]
    assert columns["n_unique"].tolist() == [6, 2, 2, 7]
    assert columns["n_comma"].tolist() == [0, 0, 0, 1]
    assert columns["dup_count"].tolist() == [1, 2, 2, 1]
    # "a" occurs 4 times and "dog" twice in the corpus: the rarest word of "a dog" is "dog"
    np.testing.assert_allclose(columns["min_logfreq"][1], np.log(2))
    np.testing.assert_allclose(columns["mean_logfreq"][1], (np.log(4) + np.log(2)) / 2)
    np.testing.assert_allclose(columns["mean_wlen"], columns["n_chars"] / columns["n_words"])


def test_the_rare_word_thresholds_are_shares_of_the_caption_count_with_a_floor_of_one() -> None:
    # 4 captions: the shares 0.5 and 0.25 give the counts 2 and 1; "dogs" occurs twice, "a" four
    # times and "dog" twice
    columns = cols.text_columns(_TEXTS, (0.5, 0.25))
    assert columns["n_rare"].tolist() == [6, 1, 1, 6]
    assert columns["n_very_rare"].tolist() == [5, 0, 0, 5]
    assert cols.rare_word_counts(4, (0.5, 0.25)) == (2, 1)
    # a share below one occurrence still counts the words that occur once
    assert cols.rare_word_counts(4, (3.7e-5, 9.3e-6)) == (1, 1)
    assert cols.rare_word_counts(542_401, (3.7e-5, 9.3e-6)) == (20, 5)  # the COCO study's counts
    assert cols.rare_word_counts(1_000_000, (3.7e-5, 9.3e-6)) == (37, 9)


def test_the_tokenizer_keeps_a_word_with_a_non_ascii_letter_whole() -> None:
    assert cols._TOKEN.findall("Ein Mädchen isst 3 Äpfel, don't_x".lower()) == [
        "ein",
        "mädchen",
        "isst",
        "3",
        "äpfel",
        "don't",
        "x",
    ]
    columns = cols.text_columns(["Ein Mädchen isst", "ein Mädchen"], (0.5, 0.25))
    assert columns["n_words"].tolist() == [3, 2]


# --------------------------------------------------------------------------------------------------
# The assembled table
# --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def table_and_inputs():
    inputs = make_inputs()
    table, spaces = compute_features(inputs, small_config())
    return table, inputs, spaces


def test_the_table_has_one_finite_float32_row_per_caption_and_the_registered_columns(
    table_and_inputs,
) -> None:
    table, _inputs, spaces = table_and_inputs
    assert table.values.shape == (240, len(feature_names(small_config())))
    assert table.values.dtype == np.float32 and np.isfinite(table.values).all()
    assert table.names == feature_names(small_config())
    assert set(spaces) == {"sbert", "sigtext", "sigimg"}


def test_columns_carry_the_values_the_group_functions_define(table_and_inputs) -> None:
    table, inputs, _ = table_and_inputs
    best = inputs.edge_scores.max(1)
    np.testing.assert_array_equal(table.column("sd_best_rt"), best)
    np.testing.assert_array_equal(
        table.column("fit_sd"),
        cosine_rows(inputs.embeddings["sigtext"], inputs.embeddings["sigimg"]),
    )
    np.testing.assert_array_equal(table.column("flow_loss"), best - inputs.flow_score)
    assert table.column("dup_count")[3] == table.column("dup_count")[7] == 2  # texts[7] = texts[3]
    in_top15 = (inputs.forward_indices == np.arange(240)[:, None]).any(1)
    np.testing.assert_array_equal(table.column("own_sd_in_top15"), in_top15)


def test_blocks_do_not_change_the_table(table_and_inputs) -> None:
    table, inputs, _ = table_and_inputs
    for chunk in (33, 240, 1_000):
        other, _ = compute_features(inputs, small_config(chunk_rows=chunk))
        for name in table.names:
            np.testing.assert_allclose(
                other.column(name), table.column(name), rtol=1e-5, atol=1e-6, err_msg=name
            )


def test_the_table_is_reproducible(table_and_inputs) -> None:
    table, inputs, _ = table_and_inputs
    again, _ = compute_features(inputs, small_config())
    np.testing.assert_array_equal(again.values, table.values)


def test_changing_a_caption_changes_only_text_columns_of_that_row(table_and_inputs) -> None:
    table, inputs, _ = table_and_inputs
    texts = list(inputs.texts)
    texts[10] = "completely different caption with seven plain words"
    other, _ = compute_features(dataclasses.replace(inputs, texts=texts), small_config())
    text_columns = set(group_names(small_config())["text"])
    same = [i for i, name in enumerate(table.names) if name not in text_columns]
    np.testing.assert_array_equal(other.values[:, same], table.values[:, same])
    changed = [table.names.index(name) for name in text_columns]
    assert (other.values[10, changed] != table.values[10, changed]).any()


def test_a_table_survives_a_save_and_load(table_and_inputs, tmp_path: Path) -> None:
    table, _, _ = table_and_inputs
    loaded = FeatureTable.load(table.save(tmp_path / "features.npz"))
    assert loaded.names == table.names
    np.testing.assert_array_equal(loaded.values, table.values)


def test_a_table_refuses_missing_extra_and_non_finite_columns() -> None:
    columns = {"a": np.zeros(4), "b": np.ones(4)}
    assert FeatureTable.from_columns(columns, ["b", "a"]).names == ("b", "a")
    with pytest.raises(IntegrityError, match="differ from the registered"):
        FeatureTable.from_columns(columns, ["a"])
    with pytest.raises(IntegrityError, match="differ from the registered"):
        FeatureTable.from_columns(columns, ["a", "b", "c"])
    with pytest.raises(IntegrityError, match="not finite"):
        FeatureTable.from_columns({"a": np.array([0.0, np.nan])}, ["a"])


def test_inputs_of_different_lengths_are_refused() -> None:
    inputs = make_inputs()
    with pytest.raises(IntegrityError, match="row count"):
        dataclasses.replace(inputs, edge_scores=inputs.edge_scores[:-1])
    with pytest.raises(IntegrityError, match="embeddings must be"):
        dataclasses.replace(inputs, embeddings={"sbert": inputs.embeddings["sbert"]})
    assert isinstance(inputs, FeatureInputs)


def write_stage02(directory: Path, inputs: FeatureInputs) -> dict:
    """The synthetic inputs as files in the layout of the stage-02 products."""
    prefix = directory / "prefix"
    prefix.mkdir(parents=True)
    np.save(prefix / frontend.EDGE_SCORES, inputs.edge_scores)
    np.save(prefix / frontend.FORWARD_INDICES, inputs.forward_indices)
    np.save(prefix / ft.TOP50_INDICES, inputs.top50_indices)
    np.save(prefix / ft.TOP50_SIMILARITIES, inputs.top50_similarities)
    # the stored reverse Top-50 of each picture: the two kept columns first, then filler
    reverse = np.concatenate([inputs.reverse_top2, np.zeros((len(inputs.texts), 48), np.int64)], 1)
    np.save(prefix / ft.REVERSE_TOP50_INDICES, reverse)
    embeddings = {}
    for name, array in inputs.embeddings.items():
        embeddings[name] = directory / f"{name}.npy"
        np.save(embeddings[name], array)
    flow = directory / "flow.npz"
    np.savez(
        flow,
        caption_row=np.arange(len(inputs.texts), dtype=np.int32),
        image_row=inputs.flow_image_row,
        rank=inputs.flow_rank,
        score=inputs.flow_score,
        origin=np.zeros(len(inputs.texts), np.int8),
    )
    return {"prefix": prefix, "embeddings": embeddings, "flow_pairs": flow}


def test_the_inputs_read_from_stage_02_files_give_the_same_table(
    table_and_inputs, tmp_path: Path
) -> None:
    table, inputs, _ = table_and_inputs
    opened = FeatureInputs.from_frontend_files(
        texts=inputs.texts, min_score=inputs.min_score, **write_stage02(tmp_path, inputs)
    )
    assert isinstance(opened.top50_indices, np.memmap)  # the big lists stay on disk
    again, _ = compute_features(opened, small_config())
    np.testing.assert_array_equal(again.values, table.values)


def test_flow_pairs_that_skip_a_caption_are_refused(table_and_inputs, tmp_path: Path) -> None:
    _, inputs, _ = table_and_inputs
    files = write_stage02(tmp_path, inputs)
    pairs = dict(np.load(files["flow_pairs"]))
    pairs["caption_row"] = pairs["caption_row"] + 1
    np.savez(files["flow_pairs"], **pairs)
    with pytest.raises(IntegrityError, match="flow pairs do not cover"):
        FeatureInputs.from_frontend_files(texts=inputs.texts, min_score=inputs.min_score, **files)
