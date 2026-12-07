"""OpenAI CLIP ViT-B/32: the patch and global image features PCM-Net reads and the text features
of CLIPScore."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ..config import ModelsConfig
from ..data.feature_store import CLIP_HEADS, FEATURE_MAP_DTYPE
from ..data.loaders import image_loader
from ..data.prefetch import to_device
from ..utils.arrays import normalize_rows
from ..utils.integrity import require
from ..utils.io import save_npy
from ..utils.resume import ChunkedArrayWriter
from .cache import (
    TEXT_BATCH_SIZE,
    EncodingJob,
    cached_or_encode,
    snapshot_path,
    text_batches,
    write_rows,
)

if TYPE_CHECKING:
    from PIL import Image
    from transformers import CLIPProcessor

CLIP_EMBEDDING = 512  # projected CLIP width (global image and text features)
IMAGE_BATCH_SIZE = 32  # images per forward pass: a speed setting, the maps do not depend on it


CLIP_COMMIT_ROWS = 8192  # of the 73.5 KiB-per-row CLIP patch bank (bounds uncommitted dirty pages)


class OpenAIClipProcessor:
    """Exact OpenAI CLIP preprocessing (clip/clip.py:68-78, commit d05afc43) plus the HF tokenizer.

    PIL bicubic resize before RGB conversion and ``ToTensor`` division, as the original; a fast
    tensor image processor is not numerically identical. Picklable for DataLoader workers.
    """

    preserve_pil_mode = True

    def __init__(self, processor: CLIPProcessor, resolution: int = 224) -> None:
        from torchvision.transforms import (
            CenterCrop,
            Compose,
            InterpolationMode,
            Normalize,
            Resize,
            ToTensor,
        )

        self._processor = processor
        self.resolution = int(resolution)
        self.image_transform = Compose(
            [
                Resize(self.resolution, interpolation=InterpolationMode.BICUBIC),
                CenterCrop(self.resolution),
                _rgb,
                ToTensor(),
                Normalize(
                    (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
                ),
            ]
        )

    def __call__(
        self,
        images: Image.Image | Sequence[Image.Image] | None = None,
        text: str | Sequence[str] | None = None,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> Mapping[str, torch.Tensor]:
        if images is None:
            return self._processor(text=text, return_tensors=return_tensors, **kwargs)
        sequence = images if isinstance(images, (list, tuple)) else [images]
        return {"pixel_values": torch.stack([self.image_transform(image) for image in sequence])}


def _rgb(image):
    return image.convert("RGB")


def load_clip(
    models: ModelsConfig, root: Path, device: str
) -> tuple[torch.nn.Module, OpenAIClipProcessor]:
    from transformers import CLIPModel, CLIPProcessor

    from .clip_vision import use_official_clip_vision

    path = snapshot_path(root / models.cache_directory, models.clip_id, models.clip_revision)
    model = CLIPModel.from_pretrained(str(path), local_files_only=True).eval()
    model = use_official_clip_vision(model).eval().to(device)
    processor = OpenAIClipProcessor(
        CLIPProcessor.from_pretrained(str(path), local_files_only=True),
        model.config.vision_config.image_size,
    )
    return model, processor


class ClipTextEncoder:
    """Projected, unnormalized CLIP text embeddings [N, 512] of the pinned checkpoint.

    The one CLIP text path: the caption bank of stage 02 (L2-normalized afterwards) and the
    CLIPScore texts of the test evaluation.
    """

    def __init__(self, models: ModelsConfig, root: Path, device: str) -> None:
        self.model, self.processor = load_clip(models, root, device)
        self.device = device

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        with torch.inference_mode():
            batch = self.processor(
                text=list(texts), padding=True, truncation=True, return_tensors="pt"
            ).to(self.device)
            output = self.model.text_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            )
            return self.model.text_projection(output.pooler_output).float().cpu().numpy()


def encode_clip_images(
    image_paths: Sequence[str], *, job: EncodingJob, models: ModelsConfig, root: Path, device: str
) -> dict[str, Path]:
    """On ``device``: raw 49 spatial tokens before ``ln_post`` [N, 49, 768], the projected
    unnormalized CLS [N, 512] (both stored as ``FEATURE_MAP_DTYPE``: the model computes in float32
    and the rows are cast once, when they are written) and the frozen CLIP head (``ln_post``
    weight/bias, projection [768, 512], float32)."""

    def encode(directory: Path) -> tuple[dict[str, Path], dict]:
        model, processor = load_clip(models, root, device)
        count = len(image_paths)
        patches = ChunkedArrayWriter(
            directory / "clip_tokens.npy", (count, CLIP_PATCH_TOKENS, CLIP_WIDTH), FEATURE_MAP_DTYPE
        )
        globals_ = ChunkedArrayWriter(
            directory / "clip_global.npy", (count, CLIP_EMBEDDING), FEATURE_MAP_DTYPE
        )
        require(
            patches.rows_done == globals_.rows_done,
            f"{directory} has inconsistent CLIP cursors",
            repair=f"Delete {directory} to re-encode",
        )
        start = patches.rows_done
        loader = image_loader(
            image_paths,
            processor,
            batch_size=IMAGE_BATCH_SIZE,
            start=start,
            kind="transformers",
            num_workers=models.num_workers,
        )
        with torch.inference_mode():
            for pixels in loader:
                output = model.vision_model(pixel_values=to_device(pixels, device))
                global_values = model.visual_projection(output.pooler_output).float().cpu().numpy()
                patch_values = output.last_hidden_state[:, 1:, :].float().cpu().numpy()
                # The one cast to the storage dtype; the check sees the stored values, so a value
                # beyond the float16 range (an infinity after the cast) stops here as well.
                global_values = global_values.astype(FEATURE_MAP_DTYPE)
                patch_values = patch_values.astype(FEATURE_MAP_DTYPE)
                require(
                    bool(np.isfinite(global_values).all() and np.isfinite(patch_values).all()),
                    "CLIP produced non-finite features (or values beyond the float16 range)",
                    repair="Check the GPU and the image files",
                )
                patches.write(start, patch_values)
                globals_.write(start, global_values)
                start += len(patch_values)
                # Both writers hold the same rows, so they commit together.
                patches.commit_every(CLIP_COMMIT_ROWS)
                globals_.commit_every(CLIP_COMMIT_ROWS)
        patches.close()
        globals_.close()
        heads = dict(
            zip(
                CLIP_HEADS,
                (
                    model.vision_model.post_layernorm.weight,
                    model.vision_model.post_layernorm.bias,
                    model.visual_projection.weight.T,
                ),
                strict=True,
            )
        )
        arrays = {"clip_tokens": patches.path, "clip_global": globals_.path}
        for name, tensor in heads.items():
            arrays[name] = save_npy(
                directory / f"{name}.npy", tensor.detach().float().cpu().numpy().copy()
            )
        metadata = {
            "model": models.clip_id,
            "revision": models.clip_revision,
            "patch_convention": "raw post-transformer tokens 1..49, pre ln_post",
            "global_convention": "projected ln_post CLS, unnormalized",
            "storage_dtype": {
                name: str(FEATURE_MAP_DTYPE) for name in ("clip_tokens", "clip_global")
            },
        }
        return arrays, metadata

    return cached_or_encode(job, models, root, encode)


def encode_clip_text(
    texts: Sequence[str], *, job: EncodingJob, models: ModelsConfig, root: Path, device: str
) -> dict[str, Path]:
    """L2-normalized CLIP text embeddings (for PCM-Net's own loss weight of ``pcmnet``)."""

    def encode(directory: Path) -> tuple[dict[str, Path], dict]:
        encoder = ClipTextEncoder(models, root, device)

        def blocks(start: int) -> Iterator[np.ndarray]:
            for batch in text_batches(texts, start, TEXT_BATCH_SIZE):
                yield normalize_rows(encoder(batch), strict=True)

        path = write_rows(directory / "clip_text.npy", (len(texts), CLIP_EMBEDDING), blocks)
        return {"clip_text": path}, {"model": models.clip_id}

    return cached_or_encode(job, models, root, encode)


CLIP_PATCH_TOKENS, CLIP_WIDTH = 49, 768  # ViT-B/32 spatial tokens (7 x 7) and transformer width
