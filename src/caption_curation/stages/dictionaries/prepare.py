"""The data dictionary of the prepare stage (01)."""

from __future__ import annotations

# ``01_prepare/data_dictionary.json``
PREPARE_DICTIONARY = {
    "scope": "The source's training captions with their decoder tokens and initial image pool, and "
    "the complete splits of the benchmarks the study evaluates on (every image with its "
    "references). Row r of tables/captions.jsonl is caption row r everywhere; paths are relative "
    "to 01_prepare/",
    "files": {
        "environment.json": "the interpreter and library versions, Java, the GPU and the pinned "
        "model snapshots this source's arms need, as found when the stage ran",
        "assets.json": "the PCM-Net vocabulary and concept embeddings the later stages read and "
        "the identity of the decoder tokens",
        "summary.json": "the caption and image counts and, per benchmark split, its metadata",
        "sample-lock.json": "only a generated pool (CC3M, SS1M): the locked random sample of "
        "the corpus the captions are",
        "tables/captions.jsonl": "one row per training caption, in caption-row order",
        "tables/images.jsonl": "one row per picture of the initial pool: pool picture r belongs "
        "to caption r",
        "tables/metadata.json": "the counts and the source description of the two tables",
        "tables/category_share.json": "how many of the training captions mention each COCO "
        "object, and their share",
        "tokens/": "the decoder tokens of the captions (input_ids.npy, target_ids.npy and, for a "
        "released PCM-Net annotation, official_loss_scores.npy; row-aligned with the captions), "
        "token_identity.json, lineage.jsonl and the PTB tokenizer's log",
        "benchmarks/<dataset>/<split>/images.jsonl": "one row per image of the benchmark split",
        "benchmarks/<dataset>/<split>/references.json": "image_id -> its reference sentences, "
        "as the annotation gives them",
        "benchmarks/<dataset>/<split>/metadata.json": "the counts and the source of the split's "
        "image table",
        "benchmarks/<dataset>/<split>/subsets.json": "NoCaps only: image_id -> its domain "
        "(in, near, out), scored as a corpus of its own",
    },
    "tables/captions.jsonl": {
        "caption_id, text": "the caption's stable id and its text",
        "split": "train",
        "source_namespace, source_key, source_version": "where the caption comes from",
        "source_image_key": "the key of the picture the caption was written for (null for a "
        "generated pool)",
    },
    "tables/images.jsonl": {
        "image_id, path, sha256": "the picture's stable id, its path from the project root and "
        "the SHA-256 of its file",
        "split, source_namespace, source_key, source_version": "where the picture comes from",
        "caption_row": "the caption the picture was drawn for (-1: none)",
        "origin": "pool or benchmark",
    },
    "tables/category_share.json": {
        "captions": "the number of training captions",
        "categories": "the 80 COCO categories, each with captions (the training captions that "
        "mention it, through the synonym list of metrics.concepts) and share (captions over "
        "all training captions)",
    },
    "benchmarks/<dataset>/<split>/images.jsonl": {
        "image_id, path, sha256, split, source_namespace, source_key, source_version, "
        "caption_row, origin": "as in tables/images.jsonl (caption_row -1, origin benchmark)",
        "reference_mean_words": "words per reference averaged over the image's references, "
        "with the word split of the metrics (metrics.concepts.words: lower-case alphabetic "
        "tokens; punctuation and digits do not count)",
    },
    "summary.json": {
        "captions, images": "the number of captions and of pool pictures",
        "benchmarks": "dataset -> split -> the split's metadata: dataset, split, namespace, "
        "annotation and its SHA-256, image_count (the images of the split) and, for NoCaps, "
        "subset_counts (the images of each domain: in, near, out)",
    },
    "assets.json": {
        "vocabulary, tag_embeddings": "the PCM-Net vocabulary and concept embeddings (paths)",
        "tokens": "the identity of the decoder tokens (tokens/token_identity.json)",
    },
}
