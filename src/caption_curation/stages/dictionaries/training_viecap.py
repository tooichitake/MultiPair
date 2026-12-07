"""The data dictionary of the training stage (05) of a ViECap profile: the layout of the PCM-Net
fits (``training.loop`` writes the same files), worded for the ViECap checkpoint payload, the
identity of a fit, the token fields of a prediction and the preparation the stage adds to its
summary."""

from __future__ import annotations

from .training import CaptionerWords, training_dictionary

VIECAP_TRAINING_DICTIONARY = training_dictionary(
    CaptionerWords(
        fits="The ViECap fits (SYN-ViECap: CLIP global vector, mapping network, GPT-2) of one "
        "method",
        directory="viecap",
        weights="the model's weights at the end of window NN (torch.save of schema, captioner "
        "('viecap'), kind ('weights'), config (the ViecapModelConfig), model, window, step, "
        "seed, precision); the entity banks are not part of it (they are cached by their own "
        "identity); only the best window's and the last window's stay",
        captioner="'viecap'",
        identity="what the checkpoints were trained on: pairs (SHA-256 of the pair columns), "
        "budget (hash of the budget), arrays (the identity of the caption arrays) and recipe "
        "(hash of the captioner, the seed, the precision and the [viecap] fields that decide "
        "the weights: batch size, warm-up, Adam betas and epsilon, learning rate, weight decay, "
        "the network, the language model, the entity prompt)",
        tokens="the tokens of the best hypothesis of the benchmark's search ([viecap.retrieval] "
        "search: the release's beam search, ranked by the average log-probability, or its "
        'greedy search) up to its length, the stop token ("." or " .") included, their '
        "summed log-probability and whether it ended on a stop token (it did not when the "
        "search ran out of tokens)",
        loss="the mean token loss of the batch, the learning rate the step used and the global "
        "gradient norm before any clipping",
        preparation="what the stage made or found before its fits: gpt2_snapshot, tokenizer "
        "(identity), arrays (identity, directory and the record of the caption arrays: caption "
        "and entity counts, share of captions without an entity, parser (the identity of the "
        "tagger that found the nouns), seconds), banks (by vocabulary: classes, cache key and "
        "directory, whether it was read from the cache and "
        "the seconds of its build) and seconds",
    )
)
