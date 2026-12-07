"""The data dictionary of the report's tables and figures and of its inputs folder.

A table (``tables/<name>.tex``) or a figure (``figures/<name>.pdf``) is one entry of the
dictionary's ``files`` (what it shows: ``dictionary_tables.TEX_TABLES``, ``FIGURES``) and one
section named after the file that lists, for each tidy table or input it reads, the columns it
uses (``READS``). The tests pin ``READS`` to what the builders read (every column named is a column
of that table, and is read), so the dictionary cannot say a column is used that is not.
"""

from __future__ import annotations

LITERATURE = (  # the columns of literature.csv that a table of the paper reads
    "cite, group, indent, label, metric, order, retrieval, setting, table, value"
)
RESULTS = "arm, captioner, domain, metric, profile, seed, value"  # a reading of results_long
FIGURES = {
    "fig_analysis": "(a-c) the CIDEr of the main captioner on the COCO, Flickr30k and "
    "NoCaps tests against the number of related images per caption (0: SynC's argmax on the "
    "extended pool, 1 and 2: the related-image control arms, 3: the main arm as a star; each "
    "tick also names the mean distinct images per retained caption), one line through the four "
    "points and a dashed line at the control arm with the main arm's sampling and one image per "
    "caption. Vector PDF, two columns wide, panel letters, one row of keys below the panels",
    "fig_gain": "The density of the gain of a re-rendered image over the pool image for "
    "the main arm's selected captions and for the captions it did not select (the bins that hold "
    "all but 0.1 % of the captions on each side) with a dashed line at each set's mean (the means "
    "are in the key), one panel with its key inside. Vector PDF, one column wide",
}
# the tidy tables and inputs each table or figure reads, with the columns it uses
READS = {
    "tables/tab_indomain.tex": {"results_long": RESULTS, "literature": LITERATURE},
    "tables/tab_crossdomain.tex": {"results_long": RESULTS, "literature": LITERATURE},
    "tables/tab_sources.tex": {"results_long": RESULTS, "literature": LITERATURE},
    "tables/tab_components.tex": {
        "results_long": RESULTS,
        "pairs": "arm, images_per_caption, mean_score, profile",
    },
    "tables/tab_design.tex": {
        "results_long": RESULTS,
        "pairs": "arm, max_reuse, pool_used_share, profile",
        "selection": "arm, group, group_mean_gain, profile, recipe_share",
    },
    "tables/tab_s_seeds_ablation.tex": {"results_long": RESULTS},
    "tables/tab_content.tex": {
        "results_long": RESULTS,
        "spice_parts": "arm, benchmark, captioner, category, f, precision, profile, recall, seed",
    },
    "tables/tab_related.tex": {
        "view_similarity": "kind, mean_similarity, profile",
        "same_photo": "measure, profile, value",
    },
    "tables/tab_pairs_sources.tex": {
        "results_long": RESULTS,
        "pairs": "arm, images_per_caption, pool_used_share, profile",
        "exposure": "arm, pictures_per_caption, profile, share_of_kept_captions",
        "audit": "arm, mean, profile, stratum",
    },
    "tables/tab_s_derived.tex": {
        "pairs": "arm, cut_score, min_score, profile, reuse_weight",
        "selection": "arm, group, long_caption_min_words, loo_r2, profile",
    },
    "tables/tab_viecap.tex": {"results_long": RESULTS},
    "tables/tab_s_viecap.tex": {"results_long": RESULTS},
    "tables/tab_s_features.tex": {"selection": "arm, features, group, profile"},
    "tables/tab_hyperparameters.tex": {
        "literature": LITERATURE,
        "pairs": "arm, other_pictures_per_caption, profile",
        "selection": "arm, features, profile, recipe_share, group",
        "hyperparameters": "captioner, key, profile, section, value",
    },
    "tables/tab_s_seeds.tex": {"results_long": RESULTS},
    "tables/tab_s_pairing.tex": {
        "pairs": "arm, effective_images, images_per_caption, max_reuse, mean_score, pairs, "
        "pairs_per_caption, profile, render_pair_share, reuse_weight, unique_images"
    },
    "tables/tab_reproduction.tex": {"results_long": RESULTS, "literature": LITERATURE},
    "tables/tab_s_exposure.tex": {
        "exposure": "arm, pictures_per_caption, profile, share_long_captions, "
        "share_of_kept_captions, share_of_samples"
    },
    "tables/tab_v4_audit.tex": {
        "audit": "arm, mean, profile, stratum",
        "audit_paired": "arm, difference, key, profile",
    },
    "tables/tab_s_selection.tex": {
        "selection": "arm, profile, recipe_share, group",
        "orderings": "arm, captured_pct, ordering, profile, share_positive, spearman_out_of_pilot",
    },
    "figures/fig_analysis.pdf": {
        "pairs": "arm, images_per_caption, profile",
        "results_long": RESULTS,
    },
    "figures/fig_gain.pdf": {
        "gain_hist": "bin_high, bin_low, captions, profile, set",
        "gain_means": "mean_gain, profile, set",
        "selection": "arm, group, profile, recipe_share",
    },
}
INPUTS = {
    "literature.csv": {
        "table, group, order": "the table of the paper the row is printed in (indomain, "
        "crossdomain, sources, viecap, or text for a number of the running text), the group "
        "heading above it and its position in the table",
        "label, indent, cite, venue, retrieval": "the method as the row prints it (indent 1: a "
        "published row of a refinement on the table's captioner, read by tab_reproduction for "
        "SynC; the comparison tables print none), its cite key, its venue label and whether "
        "it retrieves at inference time (1) or not (0)",
        "captioner": "the captioner a number was measured with when it is not the table's own "
        "(empty otherwise)",
        "setting, metric, value": "the setting (coco, flickr30k, coco2flickr, flickr2coco, "
        "nocaps_in, nocaps_near, nocaps_out, nocaps_all, cc3m2coco, ss1m2coco, recipe), the "
        "published metric (BLEU-4, METEOR, ROUGE-L, CIDEr, SPICE) and the number as published",
        "source_table, source_page, note": "where the number stands in its paper and a note (the "
        "note 'ViT-L/14' marks a number measured with the larger image encoder)",
    },
    "history.csv": {
        "key, value, unit": "a number measured in an earlier revision, named by letters (its "
        "macro name) with its unit",
        "source_record, source_sha256, note": "the record the number was read from, the SHA-256 "
        "the report checks it against and a note",
    },
    "examples.json": {
        "schema": "the value examples-v1",
        "<figure>": "for each example figure: the reason for the picks and either a rule (seed, "
        "count, filters) or the ids of the picks with a reason; the rule of the supplement's "
        "training pairs also names the caption sources (sources) and draws count captions in "
        "each with the seed",
    },
}
