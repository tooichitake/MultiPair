"""The initial synthetic pool of a source: one image per training caption.

COCO and Flickr30k use the released SynthImgCap pixels in their published metadata order
(``released_initial_pool``); CC3M and SS1M generate an SD1.4 image per caption of their locked
sample (``generated_initial_pool``). Caption and image IDs keep the namespaces of the
reused feature banks, so those banks align row by row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..data.tables import caption_record, image_record, stable_source_id
from ..generation.recipes import GenerationExecutionOptions, GenerationSettings
from ..utils.integrity import require, sha256_file
from ..utils.io import hash_json, read_json, write_json
from .catalog import Catalog


@dataclass(frozen=True)
class InitialPool:
    captions: list[dict]
    images: list[dict]
    metadata: dict


def _published_lines(path: Path) -> list[str]:
    """Lines of an author text file, content kept exactly (only the line end is removed)."""
    result = []
    with path.open(encoding="utf-8", newline="") as stream:
        for value in stream:
            value = value.removesuffix("\n")
            result.append(value.removesuffix("\r"))
    return result


def released_initial_pool(catalog: Catalog, options: dict, dataset: str) -> InitialPool:
    """The released SynthImgCap pool of COCO or Flickr30k with its captions, in published order."""
    source = options["sync_synthimgcap"][dataset]
    if dataset == "flickr30k":
        names_path = catalog.find(source["metadata_key"], source["image_ids_file"])
        texts_path = catalog.find(source["metadata_key"], source["prompts_file"])
        source_ids, prompts = _published_lines(names_path), _published_lines(texts_path)
        require(
            len(source_ids) == len(prompts) == source["expected_pairs"],
            "Published Flickr30k image IDs and prompts must cover the complete pool",
            repair="Prepare the author metadata files again",
        )
        require(
            all(value.isascii() and value.isdecimal() for value in source_ids),
            "Flickr30k synthetic image IDs must be decimal",
            repair="Check image_ids.txt",
        )
        names = [value + ".jpg" for value in source_ids]
        texts = dict(zip(names, prompts, strict=True))
        namespace = "synthimgcap-flickr30k-author-metadata-v1"
    else:
        key = options["sync_synthimgcap"]["annotation_key"]
        scope = ("coco", "mscoco")
        names_path = catalog.find(key, options["sync_synthimgcap"]["metadata_images"], scope=scope)
        texts_path = catalog.find(
            key, options["sync_synthimgcap"]["metadata_captions"], scope=scope
        )
        names, texts = read_json(names_path), read_json(texts_path)
        namespace = f"sync-synthimgcap-{dataset}-v1.0"
    expected = source["expected_pairs"]
    require(
        len(names) == expected and len(set(names)) == expected and set(names) == set(texts),
        f"Released {dataset} metadata is incomplete or inconsistent",
        repair="Prepare the metadata again",
    )
    files = catalog.images(source["pixels_key"])
    require(
        {Path(name).name for name in names} == set(files),
        f"The prepared {dataset} pixels differ from the released metadata population",
        repair="Prepare the synthetic image archives again",
    )
    version = sha256_file(texts_path)
    captions, images = [], []
    for row, name in enumerate(names):
        caption_id = stable_source_id("caption", namespace, name, version)
        captions.append(caption_record(caption_id, texts[name], namespace, name, version, name))
        file = files[Path(name).name]
        images.append(
            image_record(
                stable_source_id("image", namespace, name, version),
                file.path.relative_to(catalog.root).as_posix(),
                file.sha256,
                split="train",
                namespace=namespace,
                key=name,
                version=version,
                caption_row=row,
                origin="pool",
            )
        )
    metadata = {
        "dataset": dataset,
        "pool": "released",
        "namespace": namespace,
        "images_metadata": str(names_path),
        "captions_metadata": str(texts_path),
        "captions_sha256": version,
        "count": len(captions),
    }
    return InitialPool(captions, images, metadata)


def _bind_pool_identity(
    directory: Path, source_profile: str, settings: GenerationSettings, captions: list[dict]
) -> None:
    """Write the identity of a new pool, or check that the existing pool has the same one.

    The pool is a dataset of its own, next to the published pools of COCO and Flickr30k, not a
    product of one run: every source of this profile with the same settings and locked captions
    reads and completes the same directory.
    """
    key = hash_json(
        {
            "source": source_profile,
            "settings": settings.__dict__,
            "captions": [row["caption_id"] for row in captions],
        }
    )[:24]
    identity = directory / "pool-identity.json"
    if identity.is_file():
        require(
            read_json(identity)["key"] == key,
            f"The pool in {directory} was made from other settings or captions",
            repair="Move that directory aside, or restore the settings and the locked sample",
        )
        return
    directory.mkdir(parents=True, exist_ok=True)
    write_json(
        identity, {"key": key, "source_profile": source_profile, "settings": settings.__dict__}
    )


def _pool_requests(captions: list[dict]) -> list:
    from ..generation.runner import GenerationRequest

    return [
        GenerationRequest(
            key=row["caption_id"],
            caption_id=row["caption_id"],
            caption=row["text"],
            prompt=row["text"],
            attempt=0,
        )
        for row in captions
    ]


def _pool_rows(captions: list[dict], images: list[dict]) -> list[dict]:
    """The pool's image rows, aligned with ``captions``."""
    by_caption = {image["caption_id"]: image for image in images}
    require(
        len(by_caption) == len(captions),
        "The initial pool is incomplete",
        repair="Rerun with --resume",
    )
    rows = []
    for row_index, caption in enumerate(captions):
        image = by_caption[caption["caption_id"]]
        rows.append(
            image_record(
                image["image_id"],
                image["path"],
                image["sha256"],
                split="train",
                namespace=image["source_namespace"],
                key=image["source_key"],
                version=image["source_version"],
                caption_row=row_index,
                origin="pool",
            )
        )
    return rows


def generated_initial_pool(
    captions: list[dict],
    *,
    directory: Path,
    source_profile: str,
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    root: Path,
    cache_dir: Path,
) -> list[dict]:
    """One SD1.4 image per caption (at most three attempts each), persistent across invocations."""
    from ..generation.runner import generate_images

    _bind_pool_identity(directory, source_profile, settings, captions)
    outcome = generate_images(
        _pool_requests(captions),
        directory,
        settings=settings,
        execution=execution,
        root=root,
        cache_dir=cache_dir,
        stop_on_exhaustion=True,
    )
    require(
        not outcome.exhausted_caption_ids,
        f"{len(outcome.exhausted_caption_ids)} captions failed every generation attempt",
        repair="Inspect the failed attempts in " + str(directory),
    )
    require(
        outcome.pending == 0,
        "The initial pool is unfinished",
        repair="Rerun the prepare stage with --resume",
    )
    return _pool_rows(captions, outcome.images)
