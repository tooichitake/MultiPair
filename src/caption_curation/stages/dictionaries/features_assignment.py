"""The data dictionary of stage 02's data-side metrics."""

from __future__ import annotations

# ``02_features_assignment/metrics/data_dictionary.json``
DATA_METRICS_DICTIONARY = {
    "scope": "Data-side proxies of each method's training pairs; no model, judge or test signal",
    "files": {
        "<method>.json": "summary (scalars) and concept_coverage rows of one method",
        "<method>.npz": "per-bin arrays of one method (see arrays)",
        "methods.csv": "one row per method: the scalar summary fields",
        "concept_coverage.csv": "concept retention by kind and source-frequency stratum",
        "exposure.csv": "per method, the kept captions grouped by the number of pictures they "
        "have: pictures_per_caption, captions, share_of_kept_captions, samples (the pairs they "
        "give), share_of_samples, long_caption_min_words, long_captions and share_long_captions "
        "(the long class is the main arm's: captions of at least long_caption_min_words "
        "whitespace-separated words; the same as 04_pairing/<arm>/metrics/exposure.csv)",
        "reuse.png / retention_by_rarity.png": "reuse histogram and survival; rarity retention",
    },
    "summary": {
        "pairs, unique_images, pool_images, max_reuse": "pair count and image use",
        "entropy_nats, effective_images": "entropy of the image-use distribution and exp of it",
        "images_used_once_share, gini_used, gini_pool": "share of single-use images; Gini",
        "top_<k>_share": "share of pairs on the round(k x unique) most used images",
        "pairs_on_images_used_at_least_<k>": "share of pairs on images with >= k pairs",
        "vendi_pairs, mean_pairwise_cosine_distance_pairs": "cosine-kernel Vendi score and mean "
        "pairwise cosine distance of the pair-weighted CLIP global features",
        "vendi_unique_images": "Vendi score of the distinct images used",
        "frechet_to_real_validation": "Frechet distance of the pair-weighted CLIP features to "
        "the real validation images (None when a set has <= 512 rows)",
        "prdc_precision/recall/density/coverage": "k-NN PRDC of a seeded pair sample against "
        "the real validation images",
        "words / concepts": "types_total/kept and rare_types_total/kept (rare: <= "
        "rare_max_frequency training captions); concepts need the dependency parser",
        "retention_by_caption_rarity_bin": "share of captions kept per caption-rarity quintile "
        "(1 = commonest)",
    },
    "arrays": {
        "reuse_histogram": "images used exactly k times, k = 0..max (k = 0: unused pool images)",
        "survival_images / survival_pairs": "share of used images / pairs on images with >= k",
        "retention_by_caption_rarity_bin": "as in the summary",
        "caption_rarity_bin_edges": "inner quintile edges of the mean content-word surprisal",
        "prdc_sample_image_rows": "the image rows of the PRDC pair sample",
    },
}
