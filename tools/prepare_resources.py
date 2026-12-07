"""Prepare every input of the pipeline before any stage runs (downloads happen only here).

    python tools/prepare_resources.py [--only STEP ...] [--sources coco,flickr30k,cc3m,ss1m]

Steps (default: all, in this order):

- ``data``      registered raw datasets (sources/dataset-registry.json) into data/raw/<key>;
                public URLs and public Google Drive files are downloaded resumably and checked
                against the registered SHA-256/size, then extracted; assets without a public
                source are listed with the folder to place them in (see sources/DATASET_ACCESS.md);
                a dataset with ``listed_images`` (NoCaps) then fetches every image its annotation
                file names, one file per request, and is indexed on its own
- ``models``    pinned model snapshots into models/huggingface (domestic mirror first, every file
                checked against the Hugging Face hashes)
- ``spice``     Stanford CoreNLP 3.6.0 jars for SPICE (Aliyun Maven mirror, recorded SHA-256)
- ``index``     data/raw/prepared-index.json with a per-file inventory of every prepared source
- ``check``     Java 8, the index, the snapshots and the SPICE jars (no download)

Mainland mirrors are used first and no proxy is needed. Nothing here runs science.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caption_curation.config import Config  # noqa: E402
from caption_curation.ingest.catalog import INDEX, SCHEMA  # noqa: E402
from caption_curation.metrics import coco  # noqa: E402
from caption_curation.pinned_models import pinned_models  # noqa: E402
from caption_curation.utils.env import ensure_java_on_path, snapshot_directory  # noqa: E402
from caption_curation.utils.integrity import sha256_file  # noqa: E402
from caption_curation.utils.io import read_json, write_json, write_jsonl  # noqa: E402

PY = sys.executable
DRIVE = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CONFIG = Config()  # the pinned repositories and revisions are the configuration defaults
FP8_TRANSFORMER = CONFIG.render_execution  # repo, revision and file of the FP8 transformer
# What to fetch of each pinned snapshot: file globs; empty = every file.
DOWNLOADS: dict[str, tuple[str, ...]] = {
    "siglip2": (),
    "clip": ("*.json", "*.txt", "*.safetensors", "pytorch_model.bin"),
    "minilm": ("*.json", "*.txt", "*.safetensors", "1_Pooling/*"),
    # FLUX.2-klein-4B: configs, tokenizer, text encoder and VAE; the transformer runs from the
    # official FP8 file below, so its BF16 shards are not downloaded.
    "flux2_klein_4b": (
        "model_index.json",
        "scheduler/*",
        "text_encoder/*",
        "tokenizer/*",
        "transformer/config.json",
        "vae/*",
        "README.md",
    ),
    "flux2_klein_4b_fp8": (FP8_TRANSFORMER.transformer_file, "README.md"),
    "qjudger_nvfp4": ("*.json", "*.safetensors", "*.jinja", "*.yaml", "README.md"),
    "sd14": (
        "model_index.json",
        "scheduler/*",
        "tokenizer/*",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "feature_extractor/*",
        "safety_checker/config.json",
        "safety_checker/model.safetensors",
    ),
}


# name -> (repository, revision, globs)
MODELS = {
    row["name"]: (row["model"], row["revision"], DOWNLOADS[row["name"]])
    for row in pinned_models(CONFIG, every_model=True)
}
GENERATED_POOL_MODELS = ("sd14",)
# SHA-256 of the Stanford CoreNLP 3.6.0 jars SPICE needs (``coco.SPICE_JARS``), recorded at the
# r9 installation.
SPICE_SHA256 = {
    "stanford-corenlp-3.6.0.jar": (
        "d341d5863276f55782c5ef73212222d6b3b48e02ae1951ab6de7618d28b12742"
    ),
    "stanford-corenlp-3.6.0-models.jar": (
        "d285157bd7887ee3018094b5dbae092e49088b023361ccdb550ee1daf9b2c9bd"
    ),
}
SPICE_MIRROR = (
    "https://maven.aliyun.com/repository/public/edu/stanford/nlp/stanford-corenlp/3.6.0/{name}"
)
SOURCE_DATASETS = {
    "coco": (
        "coco_karpathy",
        "coco2014_images",
        "sync_annotations",
        "synthimgcap_coco",
        "pcmnet_assets",
        "pcmnet_training_annotations",
        "nocaps_val",  # a benchmark of the COCO profile (out-of-domain objects)
    ),
    "flickr30k": (
        "coco_karpathy",
        "coco2014_images",
        "flickr30k_images",
        "synthimgcap_flickr30k",
        "synthimgcap_flickr30k_metadata",
        "pcmnet_assets",
        "pcmnet_flickr30k_annotations",
        "pcmnet_flickr30k_vocabulary",
    ),
    "cc3m": (
        "coco_karpathy",
        "coco2014_images",
        "cc3m_captions",
        "pcmnet_assets",
    ),
    "ss1m": (
        "coco_karpathy",
        "coco2014_images",
        "ss1m_corpus",
        "pcmnet_assets",
    ),
}


def download(url: str, target: Path, *, sha256: str | None = None) -> Path:
    """Resumable download (``tools/ranged_download.py`` when the server supports ranges)."""
    if target.is_file() and (sha256 is None or sha256_file(target) == sha256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [PY, str(ROOT / "tools/ranged_download.py"), url, str(target)]
    if sha256:
        command += ["--sha256", sha256]
    if subprocess.run(command, check=False).returncode != 0:
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, 16 * 1024 * 1024)
        os.replace(partial, target)
    if sha256 and sha256_file(target) != sha256:
        raise SystemExit(f"{target} does not match the registered SHA-256")
    return target


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                path = Path(member.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise SystemExit(f"Unsafe member {member.filename} in {archive}")
            package.extractall(destination)
    else:
        with tarfile.open(archive) as package:
            package.extractall(destination, filter="data")


def prepare_data(keys: list[str]) -> None:
    registry = read_json(ROOT / "sources/dataset-registry.json")["datasets"]
    manual = []
    for key in keys:
        entry = registry[key]
        content = ROOT / "data/raw" / key
        downloads = ROOT / "data/raw/downloads" / key
        files = []
        for asset in entry["assets"]:
            if asset.get("url"):
                url = asset["url"]
            elif asset.get("drive_file_id"):
                url = DRIVE.format(id=asset["drive_file_id"])
            else:
                if not (content / asset["filename"]).exists() and not any(content.rglob("*")):
                    manual.append((key, asset["filename"], entry.get("access_note", "")))
                continue
            recipe = entry.get("extract")
            target = (downloads if recipe else content) / asset["filename"]
            files.append(download(url, target, sha256=asset.get("sha256")))
        recipe = entry.get("extract")
        if (
            recipe
            and files
            and not any(path.is_file() for path in content.rglob("*") if path.parent != content)
        ):
            if recipe == "split_zip":
                merged = downloads / "annotations_full.zip"
                subprocess.run(["zip", "-s", "0", str(files[1]), "--out", str(merged)], check=True)
                extract(merged, content)
            elif recipe == "concat_tar":
                merged = downloads / "images.tar"
                with merged.open("wb") as stream:
                    for part in sorted(files):
                        with part.open("rb") as source:
                            shutil.copyfileobj(source, stream, 16 * 1024 * 1024)
                extract(merged, content)
            else:
                for archive in files:
                    if archive.suffix in (".zip", ".tar", ".gz", ".tgz"):
                        extract(archive, content)
        if entry.get("listed_images"):
            fetch_listed_images(key, entry)
        print("ready", key, content.relative_to(ROOT))
    for key, name, note in manual:
        print(f"MANUAL: place {name} under data/raw/{key}/ ({note})")


LISTED_IMAGE_WORKERS = 8  # parallel requests (one Open Images S3 stream gives about 100 KB/s)


def _fetch_listed_image(url: str, target: Path, size: tuple[int, int]) -> int:
    """Download one listed image unless it is present and decodes to ``size`` (width, height);
    returns its byte count."""
    from PIL import Image

    def ok(path: Path) -> bool:
        try:
            with Image.open(path) as image:
                image.load()
                return image.size == size
        except (OSError, ValueError):
            return False

    if target.is_file() and ok(target):
        return target.stat().st_size
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            if ok(partial):
                os.replace(partial, target)
                return target.stat().st_size
            raise OSError(f"{url} does not decode to {size}")
        except OSError as error:
            if attempt == 5:
                raise SystemExit(f"{url}: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_listed_images(key: str, entry: dict) -> None:
    """Every image the annotation file of ``key`` names (``listed_images``), then the dataset's
    receipt, inventory and index entry (the index keeps every other dataset as it is)."""
    from concurrent.futures import ThreadPoolExecutor

    spec = entry["listed_images"]
    content = ROOT / "data/raw" / key
    annotation = read_json(content / spec["annotation"])
    directory = content / spec["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            spec["url"].format(**image),
            directory / image["file_name"],
            (int(image["width"]), int(image["height"])),
        )
        for image in annotation["images"]
    ]
    begin = time.time()
    with ThreadPoolExecutor(LISTED_IMAGE_WORKERS) as pool:
        sizes = list(pool.map(lambda job: _fetch_listed_image(*job), jobs))
    rows = []
    for path in sorted(content.rglob("*")):
        if path.is_file() and not path.name.endswith(".part"):
            rows.append(
                {
                    "member": path.relative_to(content).as_posix(),
                    "sha256": sha256_file(path),
                    "size": path.stat().st_size,
                }
            )  # sha256_file drops the page cache behind its reads
    inventory = f"data/raw/inventory/{key}.jsonl"
    write_jsonl(ROOT / inventory, rows)
    record = f"evidence/resources/{key}/acquisition.json"
    files = {row["member"]: row for row in rows}
    write_json(
        ROOT / record,
        {
            "key": key,
            "source": entry["source"],
            "annotation": {
                "path": f"data/raw/{key}/{spec['annotation']}",
                "observed_sha256": files[spec["annotation"]]["sha256"],
                "size_bytes": files[spec["annotation"]]["size"],
                "drive_file_id": entry["assets"][0].get("drive_file_id"),
            },
            "images": {
                "url_pattern": spec["url"],
                "count": len(jobs),
                "bytes": int(sum(sizes)),
                "check": "decodes with PIL to the width and height of the annotation file",
            },
            "integrity_scope": "observed_sha256_only (inventory)",
            "seconds": round(time.time() - begin, 1),
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    index = read_json(ROOT / INDEX)
    index["datasets"][key] = {
        "content_directory": f"data/raw/{key}",
        "inventory": inventory,
        "source_record": record,
    }
    write_json(ROOT / INDEX, index)
    print("indexed", key, len(rows), "files", f"{sum(sizes) / 2**30:.2f} GiB of images")


def snapshot_complete(repository: str, revision: str, patterns: tuple[str, ...] = ()) -> bool:
    """The snapshot exists and holds every file the download asks for (a pattern with a wildcard
    needs at least one match); a directory with some other file of the repository is not enough."""
    cache = ROOT / CONFIG.models.cache_directory
    snapshot = snapshot_directory(cache, repository, revision)
    if not (snapshot.is_dir() and any(snapshot.iterdir())):
        return False
    return all(any(snapshot.glob(pattern)) for pattern in patterns)


def prepare_models(names: list[str]) -> None:
    for name in names:
        repository, revision, patterns = MODELS[name]
        if snapshot_complete(repository, revision, patterns):
            print("present", repository, revision)
            continue
        command = [PY, str(ROOT / "tools/fetch_hf_snapshot.py"), repository, "--revision", revision]
        for pattern in patterns:
            command += ["--include", pattern]
        subprocess.run(command, check=True)


def prepare_spice() -> None:
    library = coco.spice_directory() / "lib"
    for name in coco.SPICE_JARS:
        sha256 = SPICE_SHA256[name]
        target = library / name
        if target.is_file() and sha256_file(target) == sha256:
            print("present", name)
            continue
        download(SPICE_MIRROR.format(name=name), target, sha256=sha256)
        print("installed", name)


def build_index() -> None:
    datasets = {}
    for content in sorted((ROOT / "data/raw").iterdir()):
        if not content.is_dir() or content.name in ("downloads", "inventory", "upstream"):
            continue
        rows = [
            {
                "member": path.relative_to(content).as_posix(),
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
            for path in sorted(content.rglob("*"))
            if path.is_file()
        ]
        inventory = f"data/raw/inventory/{content.name}.jsonl"
        write_jsonl(ROOT / inventory, rows)
        datasets[content.name] = {
            "content_directory": f"data/raw/{content.name}",
            "inventory": inventory,
        }
        print("indexed", content.name, len(rows), "files")
    write_json(ROOT / INDEX, {"schema": SCHEMA, "datasets": datasets})


def check(sources: list[str]) -> int:
    problems = []
    try:
        coco.check_java8(ensure_java_on_path())
    except FileNotFoundError:
        problems.append("Java 8 is missing (environment file: openjdk=8)")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        problems.append(str(error))
    if not (ROOT / INDEX).is_file():
        problems.append(f"{INDEX} is missing (run --only index)")
    else:
        index = read_json(ROOT / INDEX)["datasets"]
        for source in sources:
            problems += [
                f"prepared input {key} is missing"
                for key in SOURCE_DATASETS[source]
                if key not in index
            ]
    for name, (repository, revision, _) in MODELS.items():
        if name in GENERATED_POOL_MODELS and not {"cc3m", "ss1m"} & set(sources):
            continue
        if not snapshot_complete(repository, revision):
            problems.append(f"model snapshot {repository}@{revision[:10]} is missing")
    for name in coco.SPICE_JARS:
        jar = coco.spice_directory() / "lib" / name
        if not jar.is_file() or jar.stat().st_size == 0:
            problems.append(f"SPICE jar {name} is missing")
    for problem in problems:
        print("MISSING:", problem)
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only", action="append", choices=("data", "models", "spice", "index", "check")
    )
    parser.add_argument(
        "--sources", default="coco", help="comma-separated sources (coco, flickr30k, cc3m, ss1m)"
    )
    parser.add_argument(
        "--models", help="comma-separated model names (default: what the sources need)"
    )
    args = parser.parse_args()
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(name, None)
    sources = [source.strip() for source in args.sources.split(",") if source.strip()]
    steps = args.only or ["data", "models", "spice", "index", "check"]
    keys = list(dict.fromkeys(key for source in sources for key in SOURCE_DATASETS[source]))
    models = (
        args.models.split(",")
        if args.models
        else [
            name
            for name in MODELS
            if name not in GENERATED_POOL_MODELS or {"cc3m", "ss1m"} & set(sources)
        ]
    )
    if "data" in steps:
        prepare_data(keys)
    if "models" in steps:
        prepare_models(models)
    if "spice" in steps:
        prepare_spice()
    if "index" in steps:
        build_index()
    if "check" in steps:
        return check(sources)
    return 0


if __name__ == "__main__":
    sys.exit(main())
