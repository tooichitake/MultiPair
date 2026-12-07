"""The data dictionary of the evaluation stage (06): one arm's readings."""

from __future__ import annotations

# ``06_evaluation/<captioner>/<arm>/data_dictionary.json``
EVALUATION_ARM_DICTIONARY = {
    "scope": "One arm's readings, computed from what stage 05 stored and nothing decoded: the "
    "chosen window of every fit and benchmark, and every metric of every domain at those "
    "windows. Paths are relative to 06_evaluation/<captioner>/<arm>/; <seed> is the training "
    "seed, <domain> a benchmark of [evaluation] benchmarks (coco, flickr30k, nocaps) or a "
    "subset of nocaps (nocaps-in, nocaps-near, nocaps-out). A subset is read at the window of "
    "its benchmark and scored as a corpus of its own images. The arms side by side are read "
    "by the report command (python -m caption_curation.report), not by this stage",
    "files": {
        "summary.json": "the arm, its seeds, windows and protocol record, the review and what "
        "readings.csv holds (written last: with readings.csv it marks a finished arm; the stage "
        "deletes both when it starts again)",
        "selection.json": "the rule, the chosen window of every fit and benchmark and the "
        "protocol record the fits were trained under",
        "selection.csv": "the same, one row per fit and benchmark",
        "windows.csv": "every window of every fit in every domain (the curves)",
        "readings.csv": "every metric of every domain at the chosen windows: per seed and the "
        "mean over the seeds (native scale)",
        "seed_<seed>/<domain>/window.json": "which window and which stored predictions the "
        "reading was computed from",
        "seed_<seed>/<domain>/scores/corpus.json": "corpus scores of the reading (written last: "
        "it marks complete scores)",
        "seed_<seed>/<domain>/scores/per_image.npz": "per-image official scores",
        "seed_<seed>/<domain>/scores/images/part-<NNNNNN>.jsonl": "the same per-image scores "
        "as sharded text rows, one row per image",
        "seed_<seed>/<domain>/scores/images/part.rows.json": "shard and row counts of those shards",
        "seed_<seed>/<domain>/extended_per_image.npz": "per-image columns of the extended "
        "metrics (a benchmark only, not a subset)",
        "seed_<seed>/<domain>/extended_lists.jsonl": "per-image object lists of the extended "
        "metrics",
        "seed_<seed>/<domain>/extended.json": "corpus summaries of the extended metrics "
        "(written last: it marks complete extended metrics)",
        "review/fits.csv": "one row per fit: the chosen window and its CIDEr (x100) on each "
        "benchmark, pairs and train hours",
        "review/review.json": "the fit rows and the image reuse of the arm's pairs",
        "review/curves_<domain>.png": "the CIDEr of every fit in the domain over its windows, "
        "a star at the chosen window",
        "review/reuse.csv": "the scalar image-reuse summary of the arm's pairs, one row",
        "review/reuse.png": "histogram of image use and the survival of pairs on reused images",
    },
    "summary.json": {
        "arm, captioner": "the arm and the captioner of the profile",
        "seeds, windows": "the training seeds read and the windows of every fit",
        "protocol_sha256": "SHA-256 of the protocol record the fits were trained under (null for "
        "a smoke profile)",
        "benchmarks, domains": "[evaluation] benchmarks and the domains read (each benchmark, "
        "then its subsets)",
        "review": "fits: the review.json rows",
        "readings": "rows (of readings.csv) and metrics (the metrics read)",
    },
    "selection.json": {
        "rule, metric": "the selection rule as one sentence and the metric it maximises",
        "arm, captioner, windows": "the arm, the captioner and the windows of every fit",
        "protocol_sha256": "SHA-256 of the protocol record the fits were trained under (null for "
        "a smoke profile)",
        "fits": "by seed and benchmark: window, step and CIDEr of the chosen window",
    },
    "selection.csv": {
        "arm, captioner, seed": "the arm, the captioner and the training seed",
        "benchmark, window, step, CIDEr": "the benchmark, the window with its highest CIDEr "
        "(the earliest of equal ones), its optimizer step and that CIDEr",
    },
    "windows.csv": {
        "arm, captioner, seed": "the arm, the captioner and the training seed",
        "window, step, domain, CIDEr": "the window, its step, the domain and the CIDEr of the "
        "fit's stored predictions there (a subset is scored as a corpus of its own images)",
    },
    "readings.csv": {
        "arm, captioner": "the arm and the captioner",
        "seed": "the training seed, or 'mean': the mean over the seeds of the per-seed values",
        "domain": "the benchmark or subset",
        "window, step": "the window the reading was taken at and its optimizer step (empty for "
        "the mean, whose seeds were read at windows of their own)",
        "metric, value": "an official metric of [evaluation] metrics and its corpus value (native "
        "scale: 0-1, CIDEr about 1)",
    },
    "seed_<seed>/<domain>/window.json": {
        "benchmark, domain": "the benchmark the domain belongs to and the domain",
        "window, step": "the window the benchmark's CIDEr chose and its optimizer step",
        "predictions, predictions_sha256": "the stored predictions file the scores were computed "
        "from (path from the project root; for a subset, its benchmark's file) and its SHA-256: "
        "a changed file scores the reading again",
    },
    "review/review.json": {
        "fits": "one row per fit: method, seed, windows, chosen (by benchmark: window, step, "
        "CIDEr), pairs and train_seconds",
        "reuse": "by method: the scalar reuse summary (pairs, unique_images, pool_images, "
        "max_reuse, entropy_nats, effective_images, images_used_once_share, gini_used, gini_pool, "
        "top_<k>_share, pairs_on_images_used_at_least_<k>)",
    },
    "seed_<seed>/<domain>/scores/corpus.json": {
        "images": "number of images scored",
        "corpus, points": "the corpus score of every metric (native scale, 0-1 except CIDEr) and "
        "the same x100",
        "metrics, spice_categories": "the scored metrics and the SPICE categories present",
        "reference_cache": "identity of the tokenized reference corpus the scores used",
        "image_ids": "the images, in the row order of per_image.npz",
    },
    "seed_<seed>/<domain>/scores/per_image.npz": {
        "Bleu_1, Bleu_2, Bleu_3, Bleu_4, METEOR, ROUGE_L, CIDEr, SPICE": "float64 [images]: the "
        "per-image score of every scored metric (sentence-level BLEU and METEOR, so the corpus "
        "value is not their mean); the columns present are listed in corpus.json 'metrics'",
        "spice_<category>_<field>": "SPICE's per-image values as it reports them (pr, re, f, tp, "
        "fp, fn, numImages: precision, recall, F-score and tuple counts) for the categories All, "
        "Object, Attribute, Relation, Color, Cardinality and Size; NaN where a category has no "
        "tuples",
    },
    "seed_<seed>/<domain>/scores/images/part-<NNNNNN>.jsonl": {
        "image_id": "the image",
        "Bleu_1, Bleu_2, Bleu_3, Bleu_4, METEOR, ROUGE_L, CIDEr, SPICE": "its per-image scores "
        "(null where undefined)",
        "SPICE_details": "category -> field -> value, as the spice_<category>_<field> columns",
    },
    "seed_<seed>/<domain>/scores/images/part.rows.json": {
        "shards, rows": "committed shards and rows",
    },
    "seed_<seed>/<domain>/extended_per_image.npz": {
        "clip__cosine, clip__clipscore, clip__reference_max_cosine, clip__refclipscore": "float "
        "[images]: image-caption cosine, CLIP-S, the best cosine to a reference caption and "
        "RefCLIP-S",
        "chair__object_mentions, chair__hallucinated_objects, chair__reference_objects": "int64 "
        "[images]: COCO objects the caption mentions, those the references do not support and "
        "those the references mention",
        "chair__has_hallucination": "bool [images]: the caption mentions a hallucinated object",
        "chair__object_recall": "float [images]: share of the references' objects the caption "
        "mentions (NaN without reference objects)",
        "gender__male_image, gender__female_image": "bool [images]: the references agree on a "
        "male or female subject",
        "gender__says_male, gender__says_female, gender__gender_error": "bool [images]: the "
        "caption uses a male word, a female word, and is wrong about the subject's gender",
        "rarity_cider__image_rarity, rarity_cider__rarity_bin": "the image's reference rarity "
        "(mean surprisal of the reference content words) and its quantile bin (0 = commonest)",
        "rare_word_recall__rare_word_recall, rare_word_recall__rare_targets": "float [images]: "
        "share of the rare reference words the caption says (NaN without rare words); int64: the "
        "number of rare reference words",
        "diversity__length, diversity__same_caption_images": "int64 [images]: caption length in "
        "words and the number of images with the identical caption",
        "diversity__copied_training_caption": "bool [images]: the caption equals a training "
        "caption after normalization",
    },
    "seed_<seed>/<domain>/extended_lists.jsonl": {
        "image_id": "the image",
        "chair__mentioned, chair__hallucinated, chair__reference": "COCO object categories the "
        "caption mentions, the hallucinated ones and those the references mention",
        "chair__reference_counts": "category -> the number of the image's references that "
        "mention it, for every object the references mention (an object counts for the recall "
        "by band when at least two references mention it)",
    },
    "seed_<seed>/<domain>/extended.json": {
        "clip": {
            "clipscore, refclipscore": "mean CLIP-S (weight x max(cosine, 0)) and mean RefCLIP-S "
            "(harmonic mean of CLIP-S and the best cosine to a reference caption)",
            "cosine, weight": "mean image-caption cosine and the CLIP-S weight",
        },
        "chair": {
            "chair_i, chair_s": "hallucinated object mentions over all object mentions, and the "
            "share of captions with a hallucinated object (COCO objects)",
            "object_mentions_per_caption, categories_mentioned": "mean object mentions per "
            "caption and the COCO categories mentioned at least once",
            "object_recall_micro, object_recall_macro": "share of the references' objects the "
            "captions mention, pooled and averaged over categories with enough reference images "
            "(null without such a category)",
            "object_js_to_references": "Jensen-Shannon divergence between the mentioned and the "
            "referenced category counts",
            "recall_by_band": "the recall of the objects that at least two references of an image "
            "mention, by how often the training captions mention the object's category "
            "(metrics.objects: bands of the share of training captions, below 1 %, 1 to 3 %, 3 "
            "to 10 %, 10 % or more; the share is 01_prepare/tables/category_share.json): one "
            "record per band, rarest first, with band, lower (inclusive) and upper (exclusive; "
            "null for the last band) share bound, categories (the band's COCO categories), "
            "instances (image x category pairs), hits (those the caption mentions) and recall "
            "(hits over instances; null without an instance)",
        },
        "gender": {
            "male_images, female_images": "images whose references agree on a male or a female "
            "subject",
            "gender_error_on_male_images, gender_error_on_female_images": "share of male images "
            "whose caption says a female word, and of female images whose caption says a male "
            "word without a female one (null without such images)",
            "female_images_called_neutral_or_male, male_images_called_neutral_or_female": "share "
            "of female images whose caption has no female word, and of male images whose caption "
            "has no male word (null without such images)",
            "male_to_female_ratio_predictions, male_to_female_ratio_references": "male over "
            "female word mentions in the captions and in the references",
        },
        "rarity_cider": {
            "mean_by_bin": "CIDEr x1 averaged within the image-rarity bins (0 = commonest); null "
            "for a bin without images",
            "edges, images_by_bin": "the inner quantile edges of the rarity and the images in "
            "each bin",
        },
        "rare_word_recall": {
            "rare_word_recall": "mean share of an image's rare reference words that the caption "
            "says, over the images that have such words (null without any)",
            "images_with_rare_words": "images that have rare reference words",
        },
        "diversity": {
            "captions, vocabulary_used, mean_length": "captions, distinct words used and mean "
            "caption length in words",
            "unique_caption_share, distinct_1, distinct_2": "share of distinct captions and of "
            "distinct unigrams and bigrams",
            "copied_training_caption_share, novel_caption_share": "share of captions equal to a "
            "training caption after normalization, and its complement",
            "rare_word_tokens_share": "share of word tokens that are rare content words of the "
            "training captions",
        },
    },
}
