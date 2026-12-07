"""The text-to-image sections: the pinned recipe (``GenerationConfig``), how it runs
(``GenerationExecutionConfig``), the render bank (``RenderConfig``) and the SD1.4 redraw."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

# The two recipe fields that no render setting may change. They enter the image identities
# (``request.image_identity`` hashes every ``GenerationConfig`` field), so they stay fields of
# ``GenerationConfig`` and a render takes these values: the plain weights, one attempt per request.
RENDER_VARIANT = ""
RENDER_ATTEMPTS_PER_CAPTION = 1


@dataclass(frozen=True)
class RecipeConfig:
    """The recipe fields a ``[render]`` section sets (``GenerationConfig`` adds ``variant`` and
    ``max_attempts_per_caption``).

    The FLUX pipeline applies the Qwen3 chat template itself and pads the text to
    ``max_sequence_length`` tokens (256, not the 512 of the model's training: see the comment on
    that field). The model is step-distilled without guidance (``guidance_embeds = false``):
    ``guidance_scale`` is not passed to the FLUX pipeline and stays only as a field of the image
    identity. Every field enters the image identities.
    """

    # The pipeline family (``generation.backends``): flux2klein or sd14.
    backend: str = "flux2klein"
    # The Hugging Face repository of the model.
    model_id: str = "black-forest-labs/FLUX.2-klein-4B"
    # Pinned 40-character commit of the model snapshot.
    model_revision: str = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    # The diffusers scheduler class.
    scheduler: str = "FlowMatchEulerDiscreteScheduler"
    width: int = 512  # picture width in pixels
    height: int = 512  # picture height in pixels
    # Denoising steps of one picture.
    num_inference_steps: int = 4
    guidance_scale: float = 1.0
    # The seed stream: the seed of a picture is a digest of its caption, the attempt policy, this
    # value and the model revision.
    base_seed: int = 1234
    # The device the generator runs on; it enters the image identity.
    device: str = "cuda"
    # The dtype the pipeline loads its weights in.
    dtype: str = "bfloat16"
    # Pictures per pipeline call.
    batch_size: int = 8
    # 256 tokens, not the 512 of the model's training: the transformer attends the
    # padding, a batch of 8 takes 2.41 s instead of 2.86 s (-16%), and the images differ from a 512
    # run exactly as much as two 512 runs differ from each other (mean pixel difference 17.6
    # against 17.2). The longest caption prompts stay below 200 tokens.
    max_sequence_length: int = 256


@dataclass(frozen=True)
class GenerationConfig(RecipeConfig):
    """A pinned text-to-image recipe: the SD1.4 pool of ``[sd_pool]`` (spelled out in ``Config``)
    or the FLUX.2-klein-4B renders of ``[render]`` (``RenderConfig.generation_config``). Every
    field enters the image identities.
    """

    variant: str = ""  # always empty (the plain weights)
    # Tries of one unchanged caption inside the generation runner: the SD1.4 pools retry up to 3
    # times; a render is one slot per request. The name is kept because it enters the image
    # identities of existing pools.
    max_attempts_per_caption: int = 1


@dataclass(frozen=True)
class GenerationExecutionConfig:
    """How a recipe runs. The defaults are the FLUX stack: the transformer blocks and VAE decoder
    compiled, the unused text-encoder layers removed and the image writing overlapped with the next
    batch (``render_execution_default`` adds the official FP8 transformer of the 4B model)."""

    # Pictures per pipeline call when it differs from the recipe's batch size; None keeps that.
    batch_size: int | None = 8
    # Write the pictures of a batch while the next one is drawn.
    writer_overlap: bool = True
    compile_denoiser: bool = True  # FLUX.2 klein only (SD1.4 uses the TensorRT UNet)
    compile_vae: bool = True  # the VAE decoder compiled (torch.compile)
    trim_text_encoder: bool = True  # FLUX.2 klein only
    transformer_variant: str = "bf16"  # FLUX.2 klein only: "bf16" | "fp8"
    # The quantized transformer file of a variant other than "bf16": all three set, or all empty
    # (bf16). They sit here, next to the variant, and not in ``GenerationConfig`` because that
    # section enters every image identity (``request.image_identity`` hashes all its fields): a new
    # field there would change the image ids of the existing pools. In the execution options they
    # reach the identities only through ``pixel_identity`` (repo and revision of the transformer).
    transformer_repo: str = ""
    transformer_revision: str = ""  # 40-character commit of the repository
    transformer_file: str = ""  # the .safetensors file inside it
    torch_threads: int | None = None  # CPU threads of the generator; None keeps torch's default
    # "torch" | "tensorrt" (SD1.4 only: the UNet as a static-batch Torch-TensorRT FP16 engine; calls
    # whose batch differs from 2 x batch_size, partition tails and retries, run the plain UNet. The
    # engine is cached by a content key when tensorrt_engine_directory, relative to the project
    # root, is set).
    denoiser_runtime: str = "torch"
    # Workspace of the TensorRT engine build, in GiB.
    tensorrt_workspace_gib: int = 4
    # Where the built TensorRT engines are cached (from the project root); None caches nothing.
    tensorrt_engine_directory: str | None = None
    # SD1.4 only: load the pipeline with its safety checker. A caption whose three attempts the
    # checker blanks (about 1 in 400) has no image, and the pool stage stops on it.
    safety_checker: bool = True


@dataclass(frozen=True)
class RenderConfig(RecipeConfig):
    """The render recipe (``[render]``): one FLUX.2-klein-4B picture of a caption, drawn from
    its text alone (no reference image, no check), 512 x 512, 4 steps, no guidance, in a render
    bank per source (``render.bank.RenderBank``) that only grows.

    The values are those of the 542,401 COCO renders (data/raw/synthimgcap_coco_flux4b; the
    stored job records them: 4B at the revision below, batches of 8, prompt padded to 256 tokens)
    so that a caption of any source gets the request and the seed the COCO renders have. The model
    is step-distilled: ``guidance_scale`` is not passed to the pipeline and stays a field of the
    image identity. The official FP8 transformer is named in ``[render_execution]``
    (``Config.render_execution``), where the transformer files of an execution live.

    The recipe fields are those of ``RecipeConfig`` (the defaults there are the 4B values); the
    plain weights and one attempt per request are constants of this module, not settings.
    """

    # The bank of a source; ``{source}`` is ``[source] name``. Relative to the project root.
    bank_directory: str = "data/raw/synthimgcap_{source}_flux4b"
    # Pictures per committed bank chunk and per generation ledger (the unit a restart repeats).
    chunk_size: int = 10_000

    def __post_init__(self) -> None:
        if not self.bank_directory:
            raise ValueError("[render] bank_directory is empty")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("[render] chunk_size must be a positive integer")

    def generation_config(self) -> GenerationConfig:
        """The ``GenerationConfig`` of the renders (the recipe fields without the bank)."""
        return GenerationConfig(
            **{item.name: getattr(self, item.name) for item in dataclasses.fields(RecipeConfig)},
            variant=RENDER_VARIANT,
            max_attempts_per_caption=RENDER_ATTEMPTS_PER_CAPTION,
        )

    def bank_path(self, root: Path | str, source: str) -> Path:
        """The render bank directory of ``source``."""
        return Path(root) / self.bank_directory.format(source=source)


def render_execution_default() -> GenerationExecutionConfig:
    """The FLUX stack with the official FP8 transformer of the 4B model
    (black-forest-labs/FLUX.2-klein-4b-fp8, the file the 542,401 COCO renders were drawn with)."""
    return GenerationExecutionConfig(
        transformer_variant="fp8",
        transformer_repo="black-forest-labs/FLUX.2-klein-4b-fp8",
        transformer_revision="5b4408e59397a4a37ccb46afe426d8ed86379441",
        transformer_file="flux-2-klein-4b-fp8.safetensors",
    )


# The two renderers of an arm's extra pictures: FLUX.2-klein-4B (``[render]``, every arm that
# renders) and SD1.4 (``[redraw]``, the ``repair_sd14`` arm: the same captions drawn
# again under the ``[sd_pool]`` recipe).
FLUX_4B, SD_14 = "flux4b", "sd14"


RENDERERS = (FLUX_4B, SD_14)


@dataclass(frozen=True)
class RedrawConfig:
    """The SD1.4 redraw (``[redraw]``): the captions an arm selects are drawn again with SD1.4
    under the recipe of ``[sd_pool]`` and ``[sd_pool_execution]`` (the pinned snapshot, 20
    DPM-Solver steps, guidance 7.5: SynC's published recipe of its generated pools; one attempt
    per caption) into a bank of their own, so that the arm ``repair_sd14`` tells a
    better generator from a second picture of the same caption. It is the generator of a
    generated pool (CC3M, SS1M); the recipe of a released pool (COCO, Flickr30k) is not
    published, and on COCO the redraw aligns slightly less well than the pool picture.

    Only the seed stream and the bank are set here. ``base_seed`` differs from the pool's
    (``[sd_pool] base_seed``): with the same stream the redraw of a caption of a generated pool
    (CC3M, SS1M) would be the pool picture again, byte for byte (the seed is a digest of the
    caption, the policy, the base seed and the model revision). ``Config`` checks that the two
    differ.
    """

    # The bank of a source; ``{source}`` is ``[source] name``. Relative to the project root.
    bank_directory: str = "data/raw/synthimgcap_{source}_sd14redraw"
    base_seed: int = 20_261_106

    def __post_init__(self) -> None:
        if not self.bank_directory:
            raise ValueError("[redraw] bank_directory is empty")
        if type(self.base_seed) is not int or not 0 <= self.base_seed < 2**63:
            raise ValueError("[redraw] base_seed must be a nonnegative 63-bit integer")

    def bank_path(self, root: Path | str, source: str) -> Path:
        """The redraw bank directory of ``source``."""
        return Path(root) / self.bank_directory.format(source=source)
