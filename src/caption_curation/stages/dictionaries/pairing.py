"""The data dictionary of the pairing stage (04)."""

from __future__ import annotations

# ``04_pairing/<arm>/data_dictionary.json``
PAIRING_DICTIONARY = {
    "scope": "One arm's training pairs over the SD pictures plus the renders it selects. Image "
    "row r < pool size is the SD picture of caption r; image row pool size + i is the render of "
    "caption renders.npz caption_row[i]. Paths are relative to 04_pairing/<arm>/",
    "files": {
        "identity.json": "the recipe, settings and inputs the arm's products were made from; a "
        "restart must bring the same",
        "renders.npz": "the arm's render set in image order",
        "renders.json": "the number of renders and what the render bank did for them",
        "features/": "the renders' feature view of the render bank: a feature store (index.json, "
        "row_map.npy and the part files) whose row i is image row pool size + i; empty for an "
        "arm without renders. Training and evaluation read it",
        "front_end.json": "where the candidate graph came from: the stage-02 prefix, or the "
        "shared union front end (key, directory, retrieval fallbacks)",
        "tradeoff/": "the arm's own weight search of the first flow (w_<weight>/ per solved "
        "weight; selection.json with the rule, the solved weights, chosen_weight and the Kneedle "
        "score of every point; tradeoff.png; absent for argmax and multi_image_no_reuse, which "
        "search none)",
        "first_pass/pairs.npz": "every pair of the first flow (one per caption that stayed)",
        "first_pass/kept.npz": "the first-flow pairs SynC's count keeps (one per caption)",
        "pairing.json": "the counts of the construction and the invariants",
        "pairs.npz": "the arm's training pairs (written last). The construction 'one_image' "
        "repeats the best pair of every caption, as often as the caption has pairs in the "
        "method's construction; no other construction repeats a (caption, picture) pair",
        "summary.json": "the recipe, the pool, the pairing counts, the invariants and the "
        "data-side metrics",
        "metrics/": "data-side metrics of the pairs per scope: <scope>.json, <scope>.npz "
        "(the fields of 02_features_assignment/metrics), reuse.png; scopes: all, render, "
        "own, other (a scope with no pair is not written); render_gain.npz (the render gain of the "
        "render set, absent for an arm without renders); exposure.csv; for the arm that renders "
        "every caption also selection_analysis.json, captured_curve.csv and gain_hist.csv",
        "metrics/exposure.csv": "the exposure of the captions: one row per number of pictures a "
        "kept caption has",
        "metrics/selection_analysis.json": "only the arm that renders every caption writes it: "
        "how much of the summed gain of a render over the pool picture the main arm's set, the "
        "random-selection arm's set and the registered orderings capture "
        "(selection/analysis.py)",
        "metrics/captured_curve.csv": "the captured gain of the orderings that order every "
        "caption, for budgets of 0 to 100 percent of the captions in steps of 1, and of the three "
        "sets (the main recipe's groups served from random orders, the random-selection arm's set "
        "and the main recipe's set) at the registered budget",
        "metrics/gain_hist.csv": "captions per bin of the gain, for all captions and for the "
        "main recipe's set",
        "../front_ends/": "the SynC front end over the union pool of each distinct render set "
        "(<key>/: identity.json, done.json, retrieval/, the prefix arrays, edge_scores.npy), "
        "shared by the arms with that set",
    },
    "renders.npz": {
        "caption_row": "caption row of each render, in image order; the render is the picture "
        "files of the arm's bank (summary.json recipe.bank_directory) names after this row",
        "image_row": "pool size + position: the union image row the pairs use for this render",
        "image_id": "the render's image id in the arm's render bank",
        "sha256": "SHA-256 of the render's JPEG (a picture is identified by it across arms); "
        "the audit stage reads these four columns to find the arm's render pairs and pictures. "
        "An arm without renders has the columns with no row",
    },
    "identity.json": {
        "schema, arm": "the stage schema and the arm",
        "selector, share, pilot_size, selection": "the recipe's selection (random, priority or "
        "none; priority serves the stage-03 ranking in groups) and its share of the captions; "
        "selection holds the seed of a random draw, the hash of the stage-03 "
        "identity a ranking was read from and, for the selector 'priority' only, its settings "
        "poor_match_share and poor_match_pool_share",
        "render_rows_sha256, render_rows": "the render set (caption rows in image order)",
        "construction": "the construction (multi_image, multi_image_no_reuse, argmax or one_image)",
        "other_pictures_per_caption, passes_without_an_own_pair": "the flows of the pictures of "
        "other captions the recipe runs (the method's 3; a control arm runs 1 or 2) and the "
        "constant of the method's pairing (pairing/construction.py)",
        "min_score, keep_count": "SynC's lowest kept score and pair count the arm inherits",
        "renderer, render": "the renderer (flux4b or sd14) and its generation settings",
        "forward_k, reverse_k, score_dtype, boundary_tolerance": "the SynC front end",
        "siglip_revision, sbert_revision": "the pinned encoders",
        "rank_tie_break, flow_cost_scale, weight_interval": "the flow settings",
        "captions_sha256, pool_images_sha256": "the source's caption texts and SD pool, in order",
    },
    "renders.json": {
        "renders": "the number of renders of the arm",
        "renderer": "flux4b or sd14",
        "ensure": "what the render bank did for the set (requested, covered, drawn, failed, "
        "chunks, seconds (wall time of the whole call: model load, drawing, encoding, "
        "committing), device (the GPU that drew them; none when the bank already held every "
        "render, as the COCO bank does), images_per_second (drawn over seconds, so over the whole "
        "call including the model load; null when nothing was drawn), "
        "verified_pictures: gate R, hashed again from the arm's own renders); "
        "null for an arm without renders",
    },
    "front_end.json": {
        "source": "'stage 02 prefix' (the SD pool's graph) or 'union front end'",
        "key, directory": "the shared union front end of this render set and renderer",
        "forward_fallback_rows, reverse_fallback_rows, elapsed_seconds": "retrieval fallbacks and "
        "wall time of the union front end",
    },
    "pairs.npz": {
        "caption_row": "int32, ascending; a caption may have several pairs (of different "
        "pictures; of one picture for the construction 'one_image')",
        "image_row": "int64: the union image row",
        "rank": "int16: the pair's rank in the caption's Top-15 candidates",
        "score": "float32: the round-trip score of the pair",
        "origin": "int8: 0 SD picture, 1 render",
        "role": "int8: 1 the caption's own picture, 2 a picture of another caption (absent for "
        "the construction 'argmax')",
    },
    "pairing.json": {
        "summary": "PairingSummary: the construction, min_score, cut_score, keep_count, "
        "reuse_weight (searched, or fixed at 0 by multi_image_no_reuse and then not searched), "
        "first-flow and kept counts, pairs, pictures per caption (the distinct pictures of a "
        "caption: 1 for every caption of one_image), own and other counts, "
        "render_share, effective_images, max_reuse; the counts of pairs are counts of training "
        "samples, so for one_image they count a repeated pair as often as it is listed",
        "invariants": "every check of pairing.invariants by name (all true: the stage stops "
        "otherwise); for one_image the checks of the method's construction, made on the pairs "
        "before the collapse, and then the checks of the collapse",
        "other_pictures_rule": "null for the argmax construction (its pairs have no roles), "
        "else the rule of the other pictures and what it did: rule, "
        "other_pictures_per_caption (one flow each), passes_without_an_own_pair (the flows a "
        "kept caption without an own pair takes "
        "part in), kept_captions, kept_captions_with_an_own_pair, "
        "kept_captions_without_an_own_pair, with_an_own_pair_with_two_other_pictures (two or "
        "more), with_an_own_pair_with_three_other_pictures and pairs; for one_image these count "
        "the distinct pictures before the collapse",
    },
    "summary.json": {
        "schema, method": "the stage schema and the arm",
        "recipe": "selector, share, pilot_size, construction, renderer, "
        "bank_directory (the arm's render bank, relative to the project root; null without "
        "renders)",
        "pool": "sd_pictures, renders (the selected ones: the retrieval pool), union (all "
        "pictures of the arm), "
        "render_share_of_captions, renders_in_pairs, "
        "priority (present for the selector 'priority' only: the renders of each group of the set "
        "in priority order, pilot, poor_match (captions of the poorly matched pool, in the "
        "stage-03 order), long_captions (captions of at least long_caption_min_words words, in the "
        "stage-03 order), which sum to renders; long_caption_min_words (the largest word count "
        "that leaves the arm's share of the captions in the class), long_class_captions (the size "
        "of the class), long_class_rendered (those in the render set, whatever the group) and "
        "long_class_share_rendered (their ratio; null without a long caption); "
        "poor_match_pool_captions (the poor_match_pool_share of the captions with the lowest best "
        "SD round-trip score), poor_match_pool_rendered and poor_match_pool_max_score (the highest "
        "best SD round-trip score of a caption of the pool); the settings poor_match_share, "
        "poor_match_pool_share; poor_match_count (the group size asked for: round(poor_match_share "
        "x captions)); order_sha256 (SHA-256 of the int64 stage-03 ranking used))",
        "renders": "renders.json",
        "front_end": "front_end.json",
        "limits": "min_score and keep_count of the first flow and the kept pairs",
        "pairing": "pairing.json summary",
        "other_pictures_rule": "pairing.json other_pictures_rule",
        "invariants": "pairing.json invariants",
        "gates": "gate P of the plan: invariants_checked and invariants_failed, kept_captions, "
        "captions_with_pairs, pairs, pairs_per_kept_caption, pairs_as_constructed (own + other "
        "pairs, or the kept pairs for a construction without roles), exit_share (captions that "
        "left the first flow), reuse_weight and whether it was searched, effective_images, "
        "max_reuse, own_pair_share, render_pair_share, bank_missing (selected captions without a "
        "render in the bank: 0) and passes",
        "render_gain": "over the arm's render set (null without renders): captions, mean_fit_sd "
        "(mean SigLIP2 cosine of a caption to its pool picture), mean_fit_render (to its render), "
        "mean_gain, median_gain (render minus pool picture) and share_gain_positive (the share of "
        "captions whose render is closer than its pool picture), and groups (null for a set "
        "without groups; else the same six numbers for each group of the set, in set order: the "
        "pilot group is a uniform sample of the source's captions, the unselected reading; the "
        "other groups are selected)",
        "exposure": "metrics/exposure.csv as rows (by_pictures_per_caption) with kept_captions, "
        "samples (the pairs) and long_caption_min_words: the word count (whitespace-separated "
        "tokens) that defines the long class, the largest count that leaves the main arm's share "
        "of the captions in the class; it is the main arm's class for every arm, so that the arms "
        "compare",
        "selection_analysis": "metrics/selection_analysis.json (null for an arm that does not "
        "render every caption)",
        "data_metrics": "the summary of every scope's metrics",
    },
    "metrics/selection_analysis.json": {
        "captions, pilot_captions": "the source's captions and the pilot's (the predictor was "
        "fitted on the pilot)",
        "budget": "share (the main recipe's share of the captions, the registered budget) and "
        "renders (its count: the floor of share x captions)",
        "repair_sha256, order_sha256": "what the analysis measured: the SHA-256 of the main "
        "recipe's render set as served (int64 caption rows in image order) and of the learned "
        "order of stage 03 (int64 caption rows); the main arm's stage 04 stores the same two "
        "(identity.json render_rows_sha256, summary.json pool.priority.order_sha256) and the "
        "analysis warns when they differ",
        "draws, seed": "the random orderings are 'draws' uniform permutations, draw d the "
        "permutation of default_rng((seed, d)); the ties of the ordering longest are broken with "
        "default_rng(seed)",
        "gain": "the gain of a render over the pool picture (SigLIP2 cosine to the render minus "
        "cosine to the pool picture) over every caption: total (the sum, the denominator of "
        "every captured share), mean, median and share_positive",
        "orderings": "by ordering (oracle: the true gain, largest first; predicted: the ridge's "
        "prediction of stage 03; rank_sum: the learned order of stage 03; lowest_sd_fit: the "
        "lowest cosine between the caption and its pool picture; longest: the most words, ties "
        "in a seeded random order; priority_groups_random: the main recipe's groups served from a "
        "random order; random_draws: a uniform order, the mean of the draws; random_arm: the "
        "set the random-selection arm renders; repair: the set the main recipe renders): "
        "captions (the budget), captured_pct (100 x the summed gain of the set over the total "
        "gain of all captions: a share of the signed total, so it can exceed 100; null when the "
        "total is not positive), mean_gain, "
        "share_positive (the share of its captions that gain), overlap_with_repair (the share of "
        "its captions the main recipe also renders) and, for the orderings that sort by a score "
        "(predicted, rank_sum, lowest_sd_fit, longest), spearman_out_of_pilot (the rank "
        "correlation of that score with the gain over the captions outside the pilot; null for "
        "a constant score, a constant gain or fewer than two such captions); random_draws and "
        "priority_groups_random hold the mean over the draws with "
        "<field>_min and <field>_max and draws; random_arm and repair are the sets themselves "
        "(captions is the size of the set)",
        "out_of_pilot": "captions outside the pilot and r2_predicted: R2 of the predicted gain "
        "against the true gain over them (1 - residual sum of squares / total sum of squares; null "
        "when that gain is constant or there is no caption outside the pilot)",
    },
    "metrics/captured_curve.csv": {
        "ordering": "the ordering (selection_analysis.json orderings)",
        "budget_pct": "the budget in percent of the captions (0 to 100 for the orderings of "
        "every caption; the main recipe's share x 100 for priority_groups_random, random_arm and "
        "repair)",
        "captured_pct": "the share of the summed gain the first budget_pct percent (captions x "
        "budget_pct // 100 of them) of the ordering capture (the set's own, for the three sets), "
        "in percent; where an ordering's curve meets the registered budget (a whole percent) it is "
        "the number selection_analysis.json gives, from the same cumulative sum",
        "captured_pct_min, captured_pct_max": "the smallest and largest of the draws (rows of "
        "random_draws and priority_groups_random only, else empty)",
    },
    "metrics/gain_hist.csv": {
        "set": "all (every caption) or selected (the main recipe's set)",
        "bin_low, bin_high": "the bin of the gain, 0.005 wide and aligned at 0, over the range "
        "the gain of all captions reaches",
        "captions": "the captions of the set whose gain falls in the bin (low <= gain < high)",
    },
    "metrics/exposure.csv": {
        "pictures_per_caption": "the number of pictures (pairs) a kept caption has; for the "
        "construction 'one_image' the number of pairs of the caption, all of its one picture",
        "captions": "the kept captions with that many pictures",
        "share_of_kept_captions": "captions over all kept captions",
        "samples": "the training samples they give: pictures per caption x captions",
        "share_of_samples": "samples over all samples (the arm's pairs); training draws pairs "
        "uniformly, so this is how often the group's captions are seen",
        "long_caption_min_words": "the word count that defines the long class (the largest "
        "count that leaves the main arm's share of the captions in the class), the same in every "
        "row",
        "long_captions": "of those captions, the ones of the long class (at least "
        "long_caption_min_words whitespace-separated words)",
        "share_long_captions": "long captions over captions",
    },
    "metrics/render_gain.npz": {
        "caption_row": "int64: the caption rows of the render set, in image order",
        "fit_sd": "float32: SigLIP2 cosine between the caption and its pool picture",
        "fit_render": "float32: SigLIP2 cosine between the caption and its render",
        "gain": "float32: fit_render - fit_sd (the label of the stage-03 pilot, here for every "
        "caption of the set)",
    },
}
