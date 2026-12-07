"""The tables of the report and their columns, for ``dictionary``."""

from __future__ import annotations

# The LaTeX tables (tables/<name>.tex, each a ``tabular`` without float): the paper item and what
# the table holds. Their numbers are fields of the tidy tables below and of the inputs folder.
TEX_TABLES = {
    "tab_indomain": "Our core arms (B@4, METEOR, ROUGE-L, CIDEr, SPICE of the three-seed "
    "means) on the COCO and Flickr30k test sets, below the published numbers of other methods "
    "(literature.csv, without the published rows of the baseline and of SynC, which are in "
    "tab_reproduction); the best number of a column is bold, the second best underlined; the "
    "main arm's row carries the mark of a second text-to-image model (double dagger)",
    "tab_crossdomain": "Our core arms trained on COCO and read on Flickr30k and NoCaps "
    "(in, near, out, all), and trained on Flickr30k and read on COCO, below the published "
    "numbers; best and second best marked; the main arm's row carries the double dagger",
    "tab_sources": "Our core arms trained on the captions of CC3M and of SS1M and read "
    "on COCO, below the published numbers of other methods; the best of our rows in bold",
    "tab_components": "The component table: the distinct images per retained caption, the mean "
    "alignment score and the CIDEr of SynC, of the two one-component steps (selective "
    "re-rendering, SynC's pairing on the extended pool; multi-image pairing on the original "
    "pool) and of the main arm on the COCO, Flickr30k and NoCaps tests, then the control arm "
    "with the main arm's sampling and one image per caption; the best CIDEr of a column over "
    "the five rows is bold",
    "tab_design": "The design table: the main arm and its variants (no reuse penalty, random "
    "selection, every caption re-rendered, SD v1.4 instead of FLUX): the share of the captions "
    "the pool re-renders, their mean alignment gain (three decimals, the unit of the gain figure), "
    "the share of the pool's pictures the "
    "pairs use, the largest number of pairs on one image and the CIDEr on the COCO, Flickr30k "
    "and NoCaps tests; the best CIDEr of a column is bold",
    "tab_content": "What the generated captions of the COCO-trained models say, on the COCO test: "
    "BLEU-4, the SPICE precision and recall of all tuples, the SPICE F of the object, attribute, "
    "color and cardinality tuples, for the source's own pairs, SynC, SynC with "
    "the extended pool, multi-image pairing on the original pool, the main arm and the control "
    "arm with one image per caption",
    "tab_related": "What the related images are, in the four caption sources: the sentence-vector "
    "similarity of a caption and the caption its related image was drawn from, of two captions "
    "of one photograph (the sources whose captions were written for photographs), of two random "
    "captions, and the SigLIP2 similarity of an own and a related image from the same generator "
    "and from different ones, of two Stable Diffusion images of a re-rendered caption (COCO "
    "only), of the original and the re-rendered image of a caption, and of two random images of "
    "the pool",
    "tab_pairs_sources": "The four caption sources side by side, one quantity per block: the pool "
    "images used by SynC and the main arm, the images per caption and the captions with one image "
    "of the main arm, the Q-Judger mean of the core arms' sampled pairs and the CIDEr gain of SynC "
    "over the source's own pairs and of the main arm over SynC on the main test set (COCO for "
    "CC3M and SS1M)",
    "tab_s_derived": "The settings the rules derive from each caption source's own data: the reuse "
    "weight, the admissibility threshold (SynC's lowest retained score on the original pool), "
    "the lowest retained score of the first flow, the minimum words of a long caption and the "
    "leave-one-out R^2 of the gain predictor, one column per source",
    "tab_reproduction": "The published CIDEr of the baseline captioner and of SynC in the four "
    "settings SynC reports with the main captioner and the two it reports with the second "
    "(COCO and NoCaps), next to our reproductions of both, one decimal",
    "tab_viecap": "The second captioner on the COCO, Flickr30k and NoCaps tests of the "
    "COCO-trained models, CIDEr and SPICE: our core arms with the same recipe as the "
    "main captioner's; the best of a column in bold; one column wide",
    "tab_s_viecap": "The second captioner on the COCO, Flickr30k and NoCaps tests of the "
    "COCO-trained models, five metrics each, one block of rows per test set in one column; the "
    "best of a block in bold",
    "tab_s_features": "The statistics of the gain predictor by group: the number of statistics "
    "of each group of the render-free features of a caption and what the group describes",
    "tab_hyperparameters": "The settings of the method and of the training recipe of "
    "every captioner, from hyperparameters.csv, selection.csv, pairs.csv and the published "
    "recipe of the baseline captioner",
    "tab_s_seeds": "The CIDEr of the core arms for each seed (two decimals, so that the mean of "
    "the printed seeds rounds to the printed mean) and the mean (one decimal), in the settings of "
    "the other caption sources and of the second captioner (the COCO settings of the main "
    "captioner are in tab_s_seeds_ablation)",
    "tab_s_seeds_ablation": "The CIDEr of every COCO arm for each seed (two decimals) on the "
    "COCO, Flickr30k and NoCaps tests, at the window each seed chose; the control arms (the "
    "variants with fewer images) are the last block",
    "tab_s_pairing": "Pairs, pairs per caption, distinct images per caption, unique and "
    "effective pictures, largest reuse, mean round-trip score and the share of pairs on "
    "re-rendered pictures of every arm trained on COCO; the control arms are the last block",
    "tab_s_exposure": "The share of the kept captions, of the training samples and of "
    "the long captions by number of pictures per caption, for SynC and the main arm",
    "tab_v4_audit": "The Q-Judger mean of the core arms' sampled pairs and of the main "
    "arm's own and other-caption renders in the four sources, and the main arm's paired "
    "difference to SynC and to the source's own pairs",
    "tab_s_selection": "For each ordering of the captions the captured share of the "
    "gain at the render budget, the share of captions that gain and the rank correlation with "
    "the gain outside the pilot (the mean gain of a set is the captured share over a constant, "
    "since every set has the budget's size, and is in orderings.csv)",
}
TABLES = {
    "results_long": {
        "file": "every metric of every domain at the chosen windows (readings.csv of stage 06 of "
        "every arm), one row per profile, captioner, arm, seed (or mean), domain and metric",
        "columns": {
            "profile, captioner, arm": "the source, the captioner and the arm (the registry id; "
            "the display name is the registry title)",
            "domain": "a benchmark (coco, flickr30k, nocaps) or a NoCaps subset (nocaps-in, "
            "nocaps-near, nocaps-out)",
            "seed": "the training seed, or 'mean': the mean over the seeds of the per-seed values",
            "window, step": "the window the benchmark's CIDEr chose and its optimizer step (empty "
            "for the mean)",
            "metric, value": "an official metric (Bleu_1..4, METEOR, ROUGE_L, CIDEr, SPICE) and "
            "its corpus value, native scale (CIDEr about 1)",
        },
    },
    "windows_long": {
        "file": "the CIDEr of every window of every fit in every domain (windows.csv of stage "
        "06): the curves",
        "columns": {
            "profile, captioner, arm, seed": "the fit",
            "window, step": "the window (1-based) and the optimizer step it ends at (checked "
            "against the milestones of the fit's budget)",
            "steps_per_window": "the window length of the fit's budget (05_training summary.json "
            "budget), the same for every window",
            "domain, metric, value": "the domain, CIDEr, and its corpus value (native scale)",
        },
    },
    "spice_parts": {
        "file": "the mean over the test images of the per-image SPICE precision, recall and F of "
        "each SPICE category, in points, of every fit at its chosen window (scores/per_image.npz "
        "of stage 06); the F of 'All' equals the SPICE of the reading",
        "columns": {
            "profile, captioner, arm, benchmark": "the fit and the test set",
            "seed": "the training seed, or 'mean': the mean over the seeds of the per-seed values",
            "category": "All, Object, Attribute, Relation, Color, Cardinality or Size",
            "precision, recall, f": "the mean of the per-image values over the images that have "
            "tuples of the category (x100); empty when no image has any",
        },
    },
    "render_use": {
        "file": "how every arm uses the re-rendered images and which captions it keeps, one row "
        "per profile, arm, measure and group (the stage-01 captions, the pairs of the arm and the "
        "main arm's priority groups)",
        "columns": {
            "profile, arm": "the source and the arm",
            "measure, group": "retained / poorly_matched (the share of the main arm's poorly "
            "matched captions that the arm keeps); own_image / kept (the share of retained "
            "captions that have a picture drawn from them); mean_words / own_image or "
            "no_own_image (the words of the retained captions with and without one, "
            "len(text.split())); render_paired_own / rendered_kept (the share of the retained "
            "captions the arm re-rendered whose render is paired with them) or renders (the share "
            "of the arm's renders that are paired with the caption they were drawn from); "
            "original_paired_own / rendered_kept (the same for the caption's pool picture); "
            "sync_image_kept / two_or_more_images (the share of the captions that SynC and the arm "
            "both retain and the arm pairs with two or more images whose SynC image is one of "
            "them; a pairing arm only)",
            "captions": "the base of the value: captions, or renders for the measure with group "
            "'renders'",
            "value": "the share or the mean words; empty when the base is empty",
        },
    },
    "checkpoint_choice": {
        "file": "the window of every fit and benchmark chosen by evaluation.selection (the highest "
        "CIDEr on the benchmark's evaluated split, the earliest of equal ones)",
        "columns": {
            "profile, captioner, arm, seed": "the fit",
            "benchmark, window, step, CIDEr": "the benchmark, its chosen window with its optimizer "
            "step and the benchmark's CIDEr there (native scale)",
        },
    },
    "diversity": {
        "file": "the diversity of the generated captions of every arm, benchmark and seed "
        "(extended.json diversity of stage 06) and its mean over the seeds",
        "columns": {
            "profile, captioner, arm, benchmark, seed": "the fit's reading (seed 'mean': the mean "
            "of the seeds)",
            "captions, vocabulary_used, mean_length": "captions, distinct words used and mean "
            "caption length in words",
            "unique_caption_share, distinct_1, distinct_2": "share of distinct captions and of "
            "distinct unigrams and bigrams",
            "copied_training_caption_share, novel_caption_share": "share of captions equal to a "
            "training caption, and its complement",
            "rare_word_tokens_share": "share of word tokens that are rare content words of the "
            "training captions",
        },
    },
    "objects": {
        "file": "the COCO objects the generated captions mention: recall and hallucination over "
        "the benchmark (band 'all') and the recall of the objects that at least two references "
        "mention by band of how often the training captions mention the category (extended.json "
        "chair of stage 06), per seed and the mean",
        "columns": {
            "profile, captioner, arm, benchmark, seed": "the reading",
            "band": "'all', or the category-frequency band 0 (rarest) to 3 (commonest)",
            "chair_i, chair_s": "(band all) hallucinated object mentions over all mentions, and "
            "the share of captions with a hallucinated object",
            "object_mentions_per_caption, object_recall_micro, object_recall_macro": "(band all) "
            "object mentions per caption, and the share of the references' objects the captions "
            "mention, pooled and averaged over categories",
            "lower, upper": "(bands) the band's share bounds of the training captions, lower "
            "inclusive, upper exclusive (empty for the last band)",
            "categories, instances, hits, recall": "(bands) COCO categories in the band, annotated "
            "image x category pairs, those the caption mentions, and their ratio",
        },
    },
    "image_groups": {
        "file": "the CIDEr of the main arm minus the control's, per image averaged over the seeds, "
        "overall and by group of test images: terciles of the mean reference length (stage 01) and "
        "bins of the rarity of the reference words (stage 06)",
        "columns": {
            "profile, captioner, benchmark, arm, control": "the comparison: the main arm minus "
            "the control (sync) on the benchmark",
            "grouping, group": "'all' (every image), 'length' (1 shortest to 3 longest) or "
            "'rarity' (1 commonest bin upwards)",
            "images": "images in the group",
            "mean_difference, median_difference": "mean and median of the per-image CIDEr "
            "difference (native scale)",
            "share_higher, share_equal, share_lower": "shares of the group's images where the main "
            "arm scores higher, equal (within 1e-9) or lower",
        },
    },
    "benchmarks": {
        "file": "the images of every benchmark's evaluated split as stage 01 prepared them",
        "columns": {
            "profile, benchmark, split": "the source, the benchmark and its evaluated split",
            "images, images_in, images_near, images_out": "its images and, for NoCaps, those of "
            "the in-, near- and out-of-domain subsets",
        },
    },
    "pairs": {
        "file": "the statistics of the training pairs of every arm (stage 02 metrics of the "
        "baselines, stage 04 summary of the arms, and the scores of pairs.npz)",
        "columns": {
            "profile, arm": "the source and the arm",
            "pairs, kept_captions, pairs_per_caption": "training pairs, captions that keep a "
            "pair, and their ratio",
            "images_per_caption": "the distinct pictures of a kept caption on average (equal to "
            "pairs_per_caption unless the arm repeats the pair of a caption)",
            "long_sample_share": "the share of the training samples that belong to long captions "
            "(a caption with k pairs gives k samples; from exposure.csv of the arm)",
            "unique_images, pool_images, effective_images": "distinct pictures used, pictures of "
            "the pool and exp of the entropy of the picture-use distribution",
            "pool_used_share": "unique_images over pool_images: the share of the pool's pictures "
            "that occur in at least one pair",
            "max_reuse, used_once_share": "pairs of the most used picture, share of the used "
            "pictures used once",
            "render_pair_share, own_pairs, other_pairs": "share of the pairs on a render, pairs "
            "with the caption's own picture and with a picture of another caption (empty without "
            "roles)",
            "reuse_weight, cut_score, min_score, exit_share": "the flow's weight, the lowest "
            "kept score of the first flow, SynC's lowest kept score and the captions that left "
            "the first flow (empty for a baseline)",
            "other_pictures_per_caption": "the pictures of other captions a kept caption with an "
            "own picture gets (a constant of the construction; empty for a baseline)",
            "mean_score": "the mean round-trip score of the pairs (score of pairs.npz); empty when "
            "some pair has none (the source's own pairs)",
        },
    },
    "view_similarity": {
        "file": "the mean cosine of the SigLIP2 image vectors of the images the main arm pairs "
        "with one caption, and of the sentence vectors of the captions behind its related "
        "images, by kind, in every caption source (the redraw by Stable Diffusion v1.4 is the "
        "COCO study's own row)",
        "columns": {
            "profile, arm": "the source and the arm (the main arm; the redraw arm for the kind "
            "redrawn)",
            "kind": "own_own (the pool picture and the render of a caption that holds both), "
            "own_related (an own image and a related one), own_related_sd, own_related_mixed and "
            "own_related_flux (the same, both Stable Diffusion, one of each, both renders), "
            "related_related (two related images), rendered_original (the pool picture and the "
            "render of every re-rendered caption), redrawn (the pool picture and the Stable "
            "Diffusion v1.4 redraw of every caption the redraw arm redraws), unrelated (every "
            "image of the arm's pool against the image half the pool away in storage order), "
            "caption_related (a caption and the caption each of its related images was drawn "
            "from: sentence vectors) and caption_random (random pairs of captions, "
            "RANDOM_PAIRS with the seed RANDOM_SEED of report/tidy_views.py)",
            "image_pairs, mean_similarity": "the pairs of the kind (image pairs, or caption "
            "pairs for the caption kinds) and their mean cosine",
        },
    },
    "same_photo": {
        "file": "captions of one photograph, in the sources whose captions come from a Karpathy "
        "release (COCO, Flickr30k): the release stage 01 read is named by its metadata.json and "
        "checked by its SHA-256; a caption matches the photographs of the release's train and "
        "restval splits whose sentences have its text (lower case, final period dropped, white "
        "space as one space)",
        "columns": {
            "profile": "the source",
            "measure": "matched (the share of the source's captions that match a photograph), "
            "related_same_photo (among SAMPLE_PAIRS related pairs of the main arm drawn with "
            "SAMPLE_SEED of report/tidy_photos.py, the share whose caption and the caption the "
            "image was drawn from share a photograph, over the pairs whose two captions both "
            "match), caption_similarity (the mean cosine of the sentence vectors of the first two "
            "captions of each photograph matched alone by two or more captions, the first PHOTOS "
            "photographs)",
            "base": "captions, pairs or photographs the value is taken over",
            "value": "the share (0-1) or the mean cosine; empty when the base is empty",
        },
    },
    "related_flows": {
        "file": "the related pairs of the main arm of the COCO study by the flow that placed "
        "them: flow k holds the related pairs of the control arm with k pictures of other "
        "captions that the control with k - 1 lacks (the main arm closes the ladder)",
        "columns": {
            "profile, arm": "the source and the main arm",
            "flow": "the flow, 1 to the main arm's pictures of other captions per caption",
            "pairs, mean_score": "the related pairs of the flow and their mean round-trip score",
        },
    },
    "judge_controls": {
        "file": "the Q-Judger rating of the COCO audit sample's captions under the pairs of the "
        "main arm and of the control with one image per caption (the control's pairs are among "
        "the main arm's, so they carry its ratings)",
        "columns": {
            "profile, arm": "the source and the arm",
            "sample_captions, pairs, rated_pairs, captions": "the sample's captions, the distinct "
            "(caption, picture) pairs the arm has on them, those the judge rated and the captions "
            "with at least one rated pair",
            "mean": "the mean over those captions of the mean rating of the caption's rated "
            "pictures (0-100)",
        },
    },
    "image_use": {
        "file": "the use of the pictures of every arm: pictures used exactly k times and the "
        "pairs on pictures used at least k times (the reuse histogram of stages 02 and 04)",
        "columns": {
            "profile, arm": "the source and the arm",
            "uses_k, images": "k and the number of pictures used exactly k times (k = 0: unused)",
            "pairs_at_least_k, share_of_pairs_at_least_k": "pairs on pictures used at least k "
            "times, and their share of all pairs",
        },
    },
    "exposure": {
        "file": "how many pictures the kept captions have and how often training sees them "
        "(exposure.csv of stages 02 and 04)",
        "columns": {
            "profile, arm": "the source and the arm",
            "pictures_per_caption, captions, share_of_kept_captions": "pictures a kept caption "
            "has, captions with that many and their share of the kept captions",
            "samples, share_of_samples": "training samples they give and their share",
            "long_caption_min_words, long_captions, share_long_captions": "the word count of the "
            "long class (the main arm's), the long captions of the group and their share",
        },
    },
    "selection": {
        "file": "the gain of the renders of every arm that renders, over its whole set (group "
        "'all') and by group of the priority set, with the selector's fit",
        "columns": {
            "profile, arm": "the source and the arm",
            "group, group_captions": "'all' or a group of the set (pilot, poor_match, "
            "long_captions) and its captions",
            "group_mean_gain, group_median_gain, group_share_positive": "mean and median of the "
            "gain of a render over the pool picture (SigLIP2 cosine) and the share of captions "
            "that gain",
            "group_mean_fit_sd, group_mean_fit_render": "mean cosine of the caption to its pool "
            "picture and to its render",
            "pilot_size, loo_r2, features": "stage 03: the pilot, its leave-one-out R2 and the "
            "number of features",
            "recipe_share, renders": "the share of the captions the arm's recipe renders and the "
            "renders of its set",
            "long_caption_min_words": "the word count of the long class of the arm's priority set",
            "out_of_pilot_captions, out_of_pilot_r2": "captions outside the pilot and the "
            "predictor's R2 on them (the selection analysis; empty without it)",
        },
    },
    "orderings": {
        "file": "the registered orderings of the selection analysis at the budget of the main "
        "recipe (selection_analysis.json of the arm that renders every caption)",
        "columns": {
            "profile, arm": "the source and the arm that wrote the analysis",
            "ordering": "'all' (every caption) or one of selection.analysis.ORDERINGS",
            "captions": "captions of the set",
            "captured_pct": "100 x the summed gain of the set over the summed gain of all captions "
            "(empty when that total is not positive)",
            "mean_gain, median_gain, total_gain, share_positive": "mean, median and sum of the "
            "gain, and the share of the set's captions that gain",
            "overlap_with_repair": "the share of the set the main recipe also renders",
            "spearman_out_of_pilot": "rank correlation of the ordering's score with the gain "
            "outside the pilot",
            "draws": "draws of a random ordering",
            "captured_pct_min, captured_pct_max, mean_gain_min, mean_gain_max, "
            "share_positive_min, share_positive_max, overlap_with_repair_min, "
            "overlap_with_repair_max": "smallest and largest over the draws",
        },
    },
    "gain_hist": {
        "file": "captions per bin of the gain, for all captions and for the main recipe's set",
        "columns": {
            "profile, arm": "the source and the arm that wrote the histogram",
            "set, bin_low, bin_high, captions": "all or selected, the bin (low inclusive) and its "
            "captions",
        },
    },
    "gain_means": {
        "file": "the mean gain of the selected and of the not selected captions (the arm that "
        "renders every caption minus the main arm's set, by the counts)",
        "columns": {
            "profile, arm": "the source and the arm that renders every caption",
            "set, captions, mean_gain": "selected or not_selected, its captions and its mean gain "
            "(render minus pool picture, SigLIP2 cosine)",
        },
    },
    "audit": {
        "file": "the Q-Judger mean (0-100) of the sampled pairs of every audited arm by stratum "
        "(judge.json strata of stage 07)",
        "columns": {
            "profile, arm, stratum": "the source, the audited arm and the stratum (sample, own, "
            "other, render, render_own, render_other)",
            "pairs, rated, invalid, render_pairs, captions": "pairs of the arm in the stratum, "
            "those with a usable rating, those without, pairs whose picture is a render, and "
            "captions with a rated pair",
            "mean": "the mean of the overall alignment score",
        },
    },
    "audit_paired": {
        "file": "the paired differences of the audit over the captions both sides rate (judge.json "
        "paired of stage 07)",
        "columns": {
            "profile, arm": "the source and the audited arm (the 'after' side)",
            "key, stratum": "the record's key ('sample', 'sample:pcmnet', 'other_vs_own', ...) "
            "and its stratum",
            "before, after": "the two sides (arm ids; own / other for other_vs_own)",
            "captions, before_mean, after_mean, difference": "captions both sides rate, the two "
            "means and after minus before (empty below two shared captions)",
        },
    },
    "cost": {
        "file": "the cost of every stage, kept as a record that no number of the paper reads: wall "
        "seconds summed over its invocations, bytes written, the device, training seconds, the "
        "pictures drawn and the retrieval of the front end",
        "columns": {
            "profile, captioner, arm, stage": "the source, the captioner (empty for a stage that "
            "does not depend on it), the arm (empty for a source stage) and the stage",
            "wall_seconds, invocations, interrupted_starts": "seconds from each start to its end "
            "summed over the stage's invocations, the invocations, and the starts that never "
            "ended (their seconds are not known and not counted)",
            "bytes_written, io_scope": "bytes the last invocation wrote (its receipt) and whether "
            "they are the process's own ('process') or the whole disk's ('disk': one job runs at "
            "a time)",
            "device": "the GPU of the receipt ('cpu' for the CPU)",
            "train_seconds": "(training) the mean over the seeds of the fit's optimizer seconds",
            "renders, render_device, pictures_drawn, images_per_second": "(selection, pairing) "
            "'bank reused' when the bank held every render, else 'drawn'; the GPU that drew; "
            "pictures drawn and drawn over the seconds of the whole call, model load included",
            "front_end_key, retrieval_seconds, shared_with": "(pairing) the union front end the "
            "arm reads, its retrieval seconds (in the row of the first arm of the key only) and "
            "the other arms that share it",
        },
    },
    "hyperparameters": {
        "file": "the resolved configuration of every profile file of the study, without the host "
        "keys, and the values the run derived from the data",
        "columns": {
            "profile, captioner": "the source and the captioner of the profile file",
            "section, key, value": "the configuration section, the (dotted) key and its value (a "
            "list is JSON text)",
            "source, record": "'config default', 'profile' (the profile file or one it extends "
            "sets it) or 'derived' (a value of a record, named in record)",
        },
    },
    "numbers": {
        "file": "every macro of macros.tex with its value and where it comes from",
        "columns": {
            "macro, value, printed": "the macro's name (letters only), its value and the text it "
            "prints",
            "kind": "record (a cell of a table above, which passes a native field through), input "
            "(literature.csv), history (history.csv) or derived (a registered function of cells)",
            "source_file, source_field, derivation": "the table or input file, the column and the "
            "row selection of each operand, and the registered function (value, difference, "
            "total, share, ratio, complement, smallest, largest, count, distinct, "
            "long_sample_share, views_per_caption)",
            "input_sha256": "the SHA-256 of the input file(s) of an input or history macro",
        },
    },
}
