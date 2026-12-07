"""Training features of renders, encoded once and appended to the render bank.

The encoder jobs are keyed by the content hashes of the pictures (``encoders.cache.image_job``),
so a picture is encoded once whichever stage or source asks, and the cache files are hard-linked
into the bank chunk. The CLIP maps come out as float16 (the encoder casts once, at the write).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ..config import ModelsConfig
from ..encoders import cache as encoder_cache
from ..encoders import clip as clip_encoder
from ..encoders import siglip as siglip_encoder
from ..utils.integrity import ordered_strings_sha256
from .bank import RenderBank

# ``encode(pictures, sha256)`` -> the feature file of every name in ``bank.ARRAYS``, one row per
# picture in order (``ensure_renders`` takes it so the tests run without a model).
EncodeFn = Callable[[Sequence[Path], Sequence[str]], Mapping[str, Path]]


def open_bank(directory: Path, models: ModelsConfig) -> RenderBank:
    """The render bank at ``directory``, tagged with the encoders that fill it."""
    return RenderBank(
        directory,
        identity={
            "clip": [models.clip_id, models.clip_revision],
            "siglip": [models.siglip_id, models.siglip_revision],
        },
    )


def picture_encoder(models: ModelsConfig, root: Path, device: str) -> EncodeFn:
    """The real ``EncodeFn`` on ``device``: CLIP B/32 patch tokens and global feature, SigLIP2
    image vector."""

    def encode(pictures: Sequence[Path], sha256: Sequence[str]) -> dict[str, Path]:
        paths = [str(path) for path in pictures]
        # The job is the ordered content hashes of the pictures: independent of where the files
        # are, and no pixel bytes are hashed here.
        digest = ordered_strings_sha256(sha256)
        clip = clip_encoder.encode_clip_images(
            paths,
            root=root,
            models=models,
            device=device,
            job=encoder_cache.image_job("clip_images", models, len(paths), digest),
        )
        siglip = siglip_encoder.encode_siglip(
            [],
            paths,
            root=root,
            models=models,
            device=device,
            job=encoder_cache.image_job("siglip", models, len(paths), digest),
        )
        return {
            "clip_patches": clip["clip_tokens"],
            "clip_global": clip["clip_global"],
            "siglip_image": siglip["siglip_image"],
        }

    return encode
