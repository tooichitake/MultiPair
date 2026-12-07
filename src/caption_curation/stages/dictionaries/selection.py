"""The data dictionary of the selection stage (03)."""

from __future__ import annotations

# ``03_selection/data_dictionary.json``
SELECTION_DICTIONARY = {
    "scope": "Which captions of one source get a FLUX.2-klein-4B render, shared by every arm that "
    "selects with the pilot: the pilot's renders and labels, the 101 render-free features of "
    "every caption, the ridge fitted on the pilot and the ranking of all captions (the learned "
    "order). Row numbers are rows of the source's caption table (01_prepare); paths are relative "
    "to 03_selection/",
    "files": {
        "identity.json": "the settings and inputs the stage's products were made from; a restart "
        "must bring the same",
        "pilot/rows.npy": "int64 [pilot]: the pilot's caption rows, ascending",
        "pilot/labels.npz": "the pilot's labels (written last: it marks the section as done)",
        "pilot/renders.json": "what the render bank did for the pilot: rows asked for, already "
        "covered, drawn, failed, the generation ledgers used and the seconds",
        "pilot/renders/": "the pilot's view of the render bank: a feature store (index.json, "
        "row_map.npy and the part files) whose row i is the render of pilot caption i",
        "features.npz": "the render-free feature table of every caption (written last of its "
        "section)",
        "columns.json": "the 101 feature names in column order",
        "typicality.npz": "the fitted k-means centres and PCA of the three embedding spaces, "
        "one array per '<space>.<name>'",
        "model/model.json": "the fitted ridge: feature names, intercept, fit report, settings",
        "model/model.npz": "the ridge's arrays",
        "ranking/predicted_gain.npy": "float64 [captions]: the predicted gain of every caption",
        "ranking/score.npy": "float64 [captions]: the rank-sum score (higher = rendered earlier)",
        "ranking/order.npy": "int64 [captions]: all caption rows, best first (the learned order)",
        "figures/selection.png": "(a) the pilot's gain labels, (b) the mean predicted gain of the "
        "captions ranked first",
        "summary.json": "the pilot, the fit and the gates",
    },
    "pilot/labels.npz": {
        "caption_row": "the pilot's caption rows (ascending)",
        "fit_sd": "SigLIP2 cosine of the caption and its SD picture",
        "fit_render": "SigLIP2 cosine of the caption and its render",
        "gain": "fit_render - fit_sd (the label the ridge learns)",
    },
    "features.npz": {
        "X": "float32 [captions, 101]: the features",
        "names": "the column names",
    },
    "model/model.json": {
        "schema": "gain-model-v1",
        "feature_names": "the columns the model was fitted on",
        "intercept": "the ridge intercept",
        "report": "FitReport: pilot_size, n_columns, alpha, alpha_index, loo_r2 (leave-one-out R2 "
        "of the pilot), train_r2, label_mean, label_std, sklearn_version",
        "config": "the [selection] settings of the fit",
    },
    "model/model.npz": {
        "quantile_table, quantile_references": "the quantile transform fitted on the pilot's "
        "feature rows",
        "embedding_mean": "mean SigLIP2 text vector that centres the text block",
        "coef": "ridge coefficients [features + text dimensions]",
    },
    "identity.json": {
        "schema": "the stage schema",
        "selection": "the [selection] settings that make the products (the share, random_seed, "
        "gates and block size are not part of it)",
        "render, render_transformer": "the FLUX render recipe and the transformer file of the "
        "pilot's renders",
        "stage_02": "min_score (the lowest round-trip score sync keeps: the bar of the columns "
        "that count served captions), the flow settings "
        "(assignment.knee.flow_settings) and keep_ratio of the stage-02 products the features "
        "read",
        "forward_k, reverse_k, siglip_revision, sbert_revision": "the SynC front end and the "
        "pinned encoders",
        "captions_sha256, caption_ids_sha256, pool_images_sha256": "the source's caption texts, "
        "caption ids and SD pool, in order",
    },
    "pilot/renders.json": {
        "requested, covered, drawn": "pilot captions asked for, already in the render bank, "
        "drawn by this stage",
        "failed, chunks, seconds": "rows whose slot failed, the generation ledgers used, wall time "
        "of the whole call (model load, drawing, encoding, committing)",
        "device, images_per_second": "the GPU that drew the renders (none when the bank already "
        "held them all) and drawn over seconds, so over the whole call including the model load "
        "(null when nothing was drawn)",
        "verified_pictures": "gate R: pilot renders whose JPEG bytes were hashed again and "
        "matched the bank's table",
    },
    "summary.json": {
        "schema, source, captions": "the stage schema, the source and its number of captions",
        "features": "columns: the number of features",
        "pilot": "size and seed of the pilot, the labels' mean, std and share positive, the mean "
        "cosines of the SD pictures and the renders, and the render bank's report",
        "model": "the fit report (as in model/model.json)",
        "predicted_gain": "mean and std over all captions, mean over the pilot",
        "gates": "SEL and R of the plan: labels_finite, loo_r2, min_r2, loo_r2_reaches_min_r2, "
        "ranking_is_a_permutation, pilot_inside_the_render_count_of_every_trained_arm (the "
        "arms [training] methods trains that read the ranking), pilot_renders (gate R: covered, "
        "drawn, failed_slots, verified_pictures), sel_passes",
    },
}
