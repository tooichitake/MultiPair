"""The pair-quality metrics against oracles written with plain loops."""

from __future__ import annotations

import time
from collections import Counter, defaultdict

import numpy as np
import pytest

from caption_curation.data.feature_store import RowArray, Segment
from caption_curation.metrics.concepts import FREQUENCY_STRATA, TermMatrix
from caption_curation.metrics.feature_distribution import (
    feature_moments,
    frechet_distance,
    iter_feature_blocks,
    mean_pairwise_cosine_distance,
    nearest_neighbour_radius,
    precision_recall_density_coverage,
    sample_rows,
    vendi_from_moments,
)
from caption_curation.metrics.pair_quality import (
    DATA_METRICS,
    DataMetricOptions,
    PairingQuality,
    concept_coverage,
    retention_by_bin,
    save_pairing_quality,
    term_retention,
)
from caption_curation.metrics.reuse import gini, image_use_counts, reuse_statistics, use_entropy
from caption_curation.utils.io import load_npz, read_json
from fakes.frequency import frequency_bin

# --------------------------------------------------------------------------------------------------
# Reuse
# --------------------------------------------------------------------------------------------------


def test_reuse_statistics_small_pool():
    stats = reuse_statistics(np.asarray([0, 0, 0, 1, 2, 2]), num_images=5, top_fractions=(0.01,))
    share = np.asarray([3, 1, 2]) / 6
    assert stats.pairs == 6
    assert stats.unique_images == 3
    assert stats.max_reuse == 3
    assert stats.effective_images == pytest.approx(np.exp(-(share * np.log(share)).sum()))
    assert stats.images_used_once_share == pytest.approx(1 / 3)
    assert stats.histogram.tolist() == [2, 1, 1, 1]
    assert stats.histogram_dict() == {"0": 2, "1": 1, "2": 1, "3": 1}
    assert stats.survival_images == pytest.approx([1.0, 2 / 3, 1 / 3])
    assert stats.survival_pairs == pytest.approx([1.0, 5 / 6, 3 / 6])
    assert stats.top_share[0.01] == pytest.approx(0.5)
    assert stats.pairs_on_images_used_at_least[2] == pytest.approx(5 / 6)
    assert stats.pairs_on_images_used_at_least[100] == 0.0
    assert stats.gini_pool == pytest.approx(gini(np.asarray([3, 1, 2, 0, 0])))
    summary = stats.summary()
    assert summary["top_0.01_share"] == pytest.approx(0.5)
    assert summary["pool_images"] == 5


def test_reuse_statistics_without_pool_and_errors():
    stats = reuse_statistics(np.asarray([4, 4, 9]))
    assert stats.histogram.tolist() == [0, 1, 1]
    assert stats.gini_pool is None
    with pytest.raises(ValueError):
        image_use_counts(np.asarray([-1, 0]))
    with pytest.raises(ValueError):
        image_use_counts(np.asarray([3]), num_images=3)
    with pytest.raises(ValueError):
        reuse_statistics(np.asarray([], dtype=np.int64), num_images=3)


def test_use_entropy_and_gini():
    assert np.exp(use_entropy(np.asarray([5, 5, 5, 5, 0]))) == pytest.approx(4.0)
    assert use_entropy(np.zeros(3)) == 0.0
    assert gini(np.ones(4)) == pytest.approx(0.0)
    assert gini(np.asarray([0, 0, 1])) == pytest.approx(2 / 3)


def test_top_share_uses_round_of_used_images():
    rows = np.repeat(np.arange(250), np.arange(250, 0, -1))
    stats = reuse_statistics(rows, top_fractions=(0.01, 0.1))
    counts = np.sort(np.bincount(rows))[::-1]
    assert stats.top_share[0.01] == pytest.approx(counts[:2].sum() / counts.sum())  # round(2.5)=2
    assert stats.top_share[0.1] == pytest.approx(counts[:25].sum() / counts.sum())


# --------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def legacy_vendi(x):
    """The r17 formula on the n x n kernel."""
    x = normalized(np.asarray(x, dtype=np.float64))
    w = np.clip(np.linalg.eigvalsh((x @ x.T) / len(x)), 0, None)
    w = w[w > 0]
    return float(np.exp(-(w * np.log(w)).sum()))


def legacy_frechet(a, b):
    from scipy import linalg

    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = np.real(linalg.sqrtm(s1 @ s2))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * root))


def brute_prdc(real, fake, k):
    def distance(a, b):
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))

    real_radius = np.sort(distance(real, real), axis=1)[:, k]
    fake_radius = np.sort(distance(fake, fake), axis=1)[:, k]
    rf = distance(fake, real)
    inside = rf <= real_radius[None, :]
    return {
        "precision": inside.any(1).mean(),
        "recall": (distance(real, fake) <= fake_radius[None, :]).any(1).mean(),
        "density": inside.sum(1).mean() / k,
        "coverage": (rf.min(0) <= real_radius).mean(),
    }


@pytest.fixture
def features():
    return np.random.default_rng(7).normal(size=(300, 16)).astype(np.float32)


def test_feature_moments_chunking_and_covariance(features):
    small = feature_moments(features, chunk_rows=17)
    large = feature_moments(features, chunk_rows=10_000)
    x = normalized(features.astype(np.float64))
    assert small.count == 300
    assert small.mean == pytest.approx(x.mean(0))
    assert small.covariance == pytest.approx(np.cov(x, rowvar=False))
    assert small.covariance == pytest.approx(large.covariance)
    raw = feature_moments(features, normalize=False)
    assert raw.covariance == pytest.approx(np.cov(features.astype(np.float64), rowvar=False))


def feature_diversity(features, rows=None, *, chunk_rows=8192):
    """Vendi score and mean pairwise cosine distance of a (multi)set of feature rows."""
    moments = feature_moments(features, rows, chunk_rows=chunk_rows)
    return {
        "rows": moments.count,
        "vendi": vendi_from_moments(moments),
        "mean_pairwise_cosine_distance": mean_pairwise_cosine_distance(moments),
    }


def test_vendi_and_pairwise_distance_match_kernel_formulas(features):
    result = feature_diversity(features, chunk_rows=64)
    assert result["vendi"] == pytest.approx(legacy_vendi(features), rel=1e-9)
    x = normalized(features.astype(np.float64))
    assert result["mean_pairwise_cosine_distance"] == pytest.approx(1 - (x @ x.T).mean())
    rows = np.asarray([0, 0, 5, 9, 9, 9])
    multiset = feature_diversity(features, rows)
    assert multiset["rows"] == 6
    assert multiset["vendi"] == pytest.approx(legacy_vendi(features[np.sort(rows)]), rel=1e-9)


def test_frechet_distance_matches_scipy_formula(features):
    other = features[:150] + 0.3
    expected = legacy_frechet(
        normalized(features.astype(np.float64)), normalized(other.astype(np.float64))
    )
    observed = frechet_distance(feature_moments(features), feature_moments(other))
    assert observed == pytest.approx(expected, rel=1e-6)
    assert frechet_distance(feature_moments(features), feature_moments(features)) == pytest.approx(
        0.0, abs=1e-6
    )


def test_prdc_matches_brute_force(features):
    real = normalized(features[:120].astype(np.float64))
    fake = normalized(features[120:].astype(np.float64) + 0.2)
    observed = precision_recall_density_coverage(real, fake, k=3, chunk_rows=13)
    expected = brute_prdc(real, fake, 3)
    for name, value in expected.items():
        assert observed[name] == pytest.approx(value), name


def test_nearest_neighbour_radius_needs_enough_points():
    with pytest.raises(ValueError):
        nearest_neighbour_radius(np.zeros((3, 2)), 3)


def test_row_array_input(tmp_path, features):
    first, second = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(first, features[:100])
    np.save(second, features[100:])
    store = RowArray(
        [
            Segment(np.load(first, mmap_mode="r"), 0, 100),
            Segment(np.load(second, mmap_mode="r"), 0, 200),
        ]
    )
    rows = np.asarray([250, 3, 3, 120, 99])
    blocks = list(iter_feature_blocks(store, rows, chunk_rows=2, normalize=False))
    assert np.concatenate(blocks) == pytest.approx(features[np.sort(rows)].astype(np.float64))
    assert feature_diversity(store)["vendi"] == pytest.approx(legacy_vendi(features), rel=1e-9)


def test_sample_rows_is_seeded():
    assert sample_rows(100, 10, seed=3).tolist() == sample_rows(100, 10, seed=3).tolist()
    assert len(set(sample_rows(100, 500, seed=3).tolist())) == 100


# --------------------------------------------------------------------------------------------------
# Lexical coverage
# --------------------------------------------------------------------------------------------------


def legacy_coverage(catalog, kept):
    """The r17 semantic_coverage_audit loop over a {caption: concepts} catalog."""
    source = Counter(c for concepts in catalog for c in concepts)
    baseline = defaultdict(lambda: {"concepts": 0, "caption_mentions": 0})
    for concept, count in source.items():
        key = (concept.split("|", 1)[0], frequency_bin(count))
        baseline[key]["concepts"] += 1
        baseline[key]["caption_mentions"] += count
    retained = Counter(c for row, concepts in enumerate(catalog) if row in kept for c in concepts)
    groups = defaultdict(lambda: {"retained_concepts": 0, "retained_caption_mentions": 0})
    for concept, count in retained.items():
        key = (concept.split("|", 1)[0], frequency_bin(source[concept]))
        groups[key]["retained_concepts"] += 1
        groups[key]["retained_caption_mentions"] += count
    rows = []
    for (kind, stratum), denominator in sorted(baseline.items()):
        value = groups[(kind, stratum)]
        rows.append(
            {
                "concept_kind": kind,
                "source_frequency": stratum,
                **denominator,
                **value,
                "concept_retention_rate": value["retained_concepts"] / denominator["concepts"],
                "caption_mention_retention_rate": value["retained_caption_mentions"]
                / denominator["caption_mentions"],
            }
        )
    return rows


def synthetic_catalog(captions=3000, seed=0):
    rng = np.random.default_rng(seed)
    kinds = ("object", "attribute", "relation", "count")
    catalog = []
    for _ in range(captions):
        size = rng.integers(0, 6)
        terms = {f"{kinds[rng.integers(0, 4)]}|w{int(rng.zipf(1.6)) % 400}" for _ in range(size)}
        catalog.append(tuple(sorted(terms)))
    return catalog


def test_concept_coverage_matches_r17_loop():
    catalog = synthetic_catalog()
    matrix = TermMatrix.build(catalog)
    kept = np.random.default_rng(1).choice(len(catalog), size=1800, replace=False)
    observed = concept_coverage(matrix, kept)
    expected = legacy_coverage(catalog, set(kept.tolist()))
    # the same rows and values as the r17 loop; the strata are in numeric order here and in string
    # order ("21-100" before "6-20") in the r17 loop
    assert sorted(observed, key=lambda row: (row["concept_kind"], row["source_frequency"])) == (
        expected
    )
    order = [row["source_frequency"] for row in observed if row["concept_kind"] == "object"]
    assert order == sorted(order, key=FREQUENCY_STRATA.index)


def test_concept_coverage_is_fast_on_a_large_matrix():
    rng = np.random.default_rng(2)
    rows, per_row, terms = 400_000, 8, 50_000
    indices = rng.integers(0, terms, size=rows * per_row).astype(np.int32)
    matrix = TermMatrix(
        np.arange(0, rows * per_row + 1, per_row, dtype=np.int64),
        indices,
        tuple(f"object|t{i}" for i in range(terms)),
    )
    kept = rng.choice(rows, size=rows // 2, replace=False)
    started = time.perf_counter()
    for _ in range(3):
        concept_coverage(matrix, kept)
    assert time.perf_counter() - started < 10


def test_term_retention_and_retention_by_bin():
    matrix = TermMatrix.from_words(["a dog", "a dog", "a zebra", "a red kite"])
    result = term_retention(matrix, np.asarray([0, 3]), rare_max_frequency=1)
    js = result.pop("js_to_source")
    assert result == {
        "types_total": 4,
        "types_kept": 3,
        "rare_types_total": 3,
        "rare_types_kept": 2,
        "rare_max_frequency": 1,
    }
    assert 0 < js < np.log(2)
    every = term_retention(matrix, np.arange(4))
    assert every["js_to_source"] == pytest.approx(0.0)  # nothing dropped: no shift


def test_concept_js_is_reported_per_kind():
    from caption_curation.metrics.pair_quality import concept_js_by_kind

    matrix = TermMatrix.build(
        [["object|dog", "attribute|red|dog"], ["object|dog"], ["object|cat", "count|two|cat"]]
    )
    shift = concept_js_by_kind(matrix, np.asarray([0, 1]))
    assert set(shift) == {"attribute", "count", "object"}
    assert shift["attribute"] == pytest.approx(0.0) and shift["count"] is None
    assert shift["object"] > 0
    bins = np.asarray([0, 0, 1, 1, 1])
    assert retention_by_bin(np.asarray([0, 2, 2]), bins, 3).tolist() == pytest.approx(
        [0.5, 1 / 3, 0.0]
    )


def test_pairing_quality_records_every_family():
    from caption_curation.metrics.pair_quality import PairingReferences, pairing_quality
    from caption_curation.utils.arrays import normalize_rows

    rng = np.random.default_rng(5)
    images = rng.normal(size=(40, 8)).astype(np.float32)
    real = normalize_rows(rng.normal(size=(20, 8)), dtype=np.float64)
    texts = [f"a dog {index % 7} cat" for index in range(60)]
    references = PairingReferences(
        images,
        real,
        feature_moments(real, normalize=False),
        TermMatrix.from_words(texts),
        TermMatrix.build([["object|dog"], ["object|cat"]] * 30),
        np.arange(60) % 5,
        np.zeros(4),
    )
    rows = rng.integers(0, 40, 60)
    quality = pairing_quality(np.arange(0, 60, 2), rows[::2], references, image_count=40)
    summary = quality.summary
    assert summary["pairs"] == 30 and summary["prdc_sample"] == 30
    assert summary["frechet_to_real_validation"] is not None  # 20 and 30 rows > 8 dimensions
    assert summary["retention_by_caption_rarity_bin"] == pytest.approx([0.5] * 5, abs=0.5)
    assert summary["concepts"]["types_total"] == 2 and quality.concept_coverage
    assert quality.arrays["reuse_histogram"].sum() == 40


def test_a_pairing_quality_record_is_written_the_same_for_both_scopes(tmp_path):
    quality = PairingQuality(
        summary={"pairs": 3},
        concept_coverage=[{"concepts": 2}],
        arrays={"retention": np.array([0.5, 1.0])},
    )
    save_pairing_quality(tmp_path, "flow", quality, method="flow")
    save_pairing_quality(tmp_path, "generated", quality, method="arm", scope="generated")
    record = read_json(tmp_path / "flow.json")
    assert list(record) == ["method", "options", "summary", "concept_coverage"]
    assert record["options"] == DataMetricOptions().__dict__ == DATA_METRICS.__dict__
    assert record["summary"] == {"pairs": 3} and record["concept_coverage"] == [{"concepts": 2}]
    assert list(read_json(tmp_path / "generated.json"))[:2] == ["method", "scope"]
    assert load_npz(tmp_path / "flow.npz")["retention"].tolist() == [0.5, 1.0]
