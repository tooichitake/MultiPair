"""The data dictionary of the training stage (05) of a PCM-Net profile."""

from __future__ import annotations

from .training import CaptionerWords, training_dictionary

PCMNET_TRAINING_DICTIONARY = training_dictionary(
    CaptionerWords(
        fits="The PCM-Net fits of one method",
        directory="pcmnet",
        weights="the model's weights at the end of window NN (torch.save of schema, captioner, "
        "kind ('weights'), the captioner's model record, window, step, seed, precision); only "
        "the best window's and the last window's stay",
        captioner="'pcmnet'",
        identity="what the checkpoints were trained on: pairs (SHA-256 of the pair columns and "
        "loss weights), budget (hash of the budget) and recipe (hash of the captioner, the "
        "seed, the precision and the [pcmnet] fields that decide the weights: batch size, "
        "warm-up, Adam betas and epsilon)",
        tokens="the beam-search tokens, their summed log-probability and whether the end token "
        "was produced",
        loss="the batch loss, the learning rate the step used and the gradient norm before "
        "value clipping",
    )
)
