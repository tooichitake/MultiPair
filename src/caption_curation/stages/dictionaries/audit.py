"""The data dictionary of the audit stage (07)."""

from __future__ import annotations

# ``07_audit/<arm>/data_dictionary.json``
AUDIT_DICTIONARY = {
    "scope": "The post-hoc audit of one arm's refined dataset (its training pairs, not what a "
    "captioner writes), made once per source for every arm of [audit] arms; nothing here feeds "
    "curation, generation or checkpoint selection. Paths are relative to 07_audit/<arm>/; "
    "../judge/ holds the ratings, kept once per (caption row, picture) pair for the whole source "
    "and shared by the arms",
    "files": {
        "summary.json": "the arm's diversity block, human export and judge summary",
        "diversity.json": "the diversity block of the arm's pairs and of the control's, from the "
        "pairs and captions alone",
        "panel.json": "the rated audit panel: which caption rows and how many pairs each stratum "
        "holds",
        "judge.json": "the judge summary of the panel per stratum and method, with the paired "
        "differences",
        "human/panel.csv": "the blind panel for raters: shuffled distinct pairs, images renamed "
        "by item number; the human/ folder holds nothing else (no key, no arm, role or render "
        "marking); a panel with typed ratings is never overwritten",
        "key/key.json": "the key from item numbers to pairs, methods and strata; it lives beside "
        "the panel folder, never inside it (keep away from raters)",
        "human/images/<item>": "the rater's copy of each item's picture (not a link)",
        "../judge/identity.json": "the judge, its model and options and the digest of its "
        "prompts that the ratings were made with",
        "../judge/records/part-<NNNNNN>.jsonl": "one rating record per distinct pair, in sharded "
        "text rows",
        "../judge/records/part.rows.json": "shard and row counts of those shards",
        "../judge/engine/session-<session>/<file>": "the judge engine's session files (options, "
        "readiness report, per-batch records and worker log)",
    },
    "summary.json": {
        "method": "the arm",
        "control": "the control arm whose pairs of the same captions are audited next to the "
        "arm's ([audit] control; null for the control itself)",
        "diversity": "the content of diversity.json",
        "human": "the human export: exported (distinct pairs), items, methods, strata (items per "
        "stratum) and strata_pairs (distinct pairs per stratum)",
        "judge": "the content of judge.json",
    },
    "diversity.json": {
        "method, control_method": "the arm and its control (control_method and control are null "
        "for the control itself)",
        "arm, control": "the diversity block of the arm's pairs and of the control's (fields "
        "below)",
    },
    "diversity.json block": {
        "pairs, captions, captions_with_pairs": "training pairs, captions of the source and "
        "captions that keep at least one pair",
        "pictures_per_caption, mean_pictures_per_caption": "number of pictures -> number of "
        "captions, and its mean over the captions with a pair",
        "unique_pictures, unique_sd_pictures, unique_render_pictures": "distinct pictures the "
        "pairs use, in total and by kind (pool picture, render)",
        "render_pair_share": "share of the pairs whose picture is a render",
        "own_pair_share": "share of the pairs whose picture was drawn from the caption's own "
        "text (null for pairs without a role column)",
        "reuse": "the reuse statistics of the pairs (metrics.reuse.ReuseStatistics): "
        "unique_images, max_reuse, entropy_nats, effective_images (exp of the entropy), "
        "images_used_once_share, gini_used, top_<fraction>_share, "
        "pairs_on_images_used_at_least_<k>",
        "reuse_histogram": "pairs per picture -> number of pictures",
        "words, concepts": "term_retention of the caption words and concepts that keep a pair: "
        "types_total, types_kept, rare_types_total, rare_types_kept, rare_max_frequency, "
        "js_to_source (Jensen-Shannon divergence in nats of the retained captions' term counts "
        "from the source's; 0 when every caption is kept); concepts is null without the "
        "dependency parser",
        "concept_js_by_kind": "js_to_source within each concept kind (null without the parser)",
    },
    "panel.json": {
        "<stratum>": "'sample' (whole captions from the front of one seeded order of all "
        "captions, every pair of the arm on them), 'own' / 'other' (the pairs of 'sample' whose "
        "picture was drawn from the caption's own text / for another caption), 'render' (pairs "
        "whose picture is a render) or 'render_own' / 'render_other' (the pairs of 'render' whose "
        "render was drawn from the caption's own text / for another caption; the renderers are "
        "compared on render_own, the caption's own render); each holds methods (the arm, and the "
        "control when it has a pair of those captions), caption_rows (sorted), arm_pairs and "
        "control_pairs",
    },
    "judge.json": {
        "judge": "the judge ('qjudger')",
        "arm, control": "the audited arm and its control (null for the control itself)",
        "panel_captions, items, distinct_pairs": "caption rows of the sample stratum, items "
        "(method x pair) and distinct (caption row, picture) pairs behind them",
        "methods": "the sample stratum by method (fields below)",
        "strata": "every stratum by method (fields below)",
        "paired": "paired comparisons over the captions both sides rate: for every stratum the "
        "control's pair (before) against the arm's (after), keyed by the stratum; for every "
        "stratum that an arm listed before this one in [audit] arms also holds (its panel is "
        "rated in the same audit), that arm's pair "
        "(before) against the arm's (after), keyed '<stratum>:<arm>' (the main arm against "
        "'pcmnet' in 'sample:pcmnet': the PCM-Net data); and 'other_vs_own' (the arm's "
        "pictures drawn for another caption against its own pictures of the same captions); each "
        "holds before, after and measures (overall, reward and group:<name> -> n, before_mean, "
        "after_mean, difference, ci_low, ci_high, p_value; bootstrap over captions)",
    },
    "judge.json by method": {
        "pairs, rated, invalid": "pairs of the method in the stratum, those with a usable rating "
        "and those without (invalid or truncated verdict, or never judged)",
        "render_pairs, captions": "pairs whose picture is a render, and captions with a rated pair",
        "overall, reward": "mean and 95% interval (mean, ci_low, ci_high; bootstrap over captions, "
        "a caption counting once with the mean of its rated pairs) of the Alignment total (0-100) "
        "and of its 0-1 reward",
        "groups": "by checklist group (Attributes, Actions, Layout, Relations, Scene): rated "
        "(captions it applies to), mean, ci_low, ci_high",
    },
    "human/panel.csv": {
        "item, caption, image": "the item number, the caption and the picture's path (images/...)",
        "alignment_1_to_5, notes": "empty columns for the rater",
    },
    "key/key.json": {
        "items": "one entry per item: item, image, pair_key, caption_row, caption, image_path, "
        "is_render, methods, roles (method -> 1 own picture, 2 another caption's, 0 no role "
        "column), strata, keys (the item keys behind the pair) and methods_by_stratum",
        "note": "a reminder to keep the file away from raters",
    },
    "../judge/identity.json": {
        "judge, model, options": "the judge, [model id, revision] and the judge options",
        "prompts_sha256": "SHA-256 of the judge's prompt files",
    },
    "../judge/records/part-<NNNNNN>.jsonl": {
        "key, caption, image_path": "the pair key, the caption and the picture the judge saw",
        "raw, output_tokens, prompt_tokens, finish_reason": "the judge's raw answer, its token "
        "counts and why it stopped",
        "parsed": "the verdict read from the answer (fields below)",
    },
    "../judge/records parsed": {
        "status": "'rated' or 'invalid_response' (malformed or truncated: never a zero score)",
        "raw, input_token_ids, output_token_ids, output_truncated": "the evidence (the token ids "
        "stay null; output_truncated: the answer hit the token ceiling)",
        "repaired": "(rated) the verdict lacked its closing brackets and was closed",
        "rating": "(rated) overall (0-100), uncertain, facets_scored and facet_pass_fraction; "
        "null when invalid",
        "parsed": "the verdict JSON; null when invalid",
        "facets, level2_scores": "(rated) the facet scores and the group means",
        "reward": "(rated) overall / 100; null when invalid",
        "derived_alignment_scope, error": "(rated) what the facet pass fraction means; (invalid) "
        "why the answer was rejected",
    },
}
