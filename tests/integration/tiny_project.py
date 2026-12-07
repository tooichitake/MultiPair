"""A tiny self-contained copy of the project with synthetic raw data (no .local, runs or models).

64 training captions with their synthetic images, a COCO-like Karpathy release with 6 validation
and 6 test images, a Flickr30k-like release with 6 validation and 6 test images (its test split is
a benchmark the fits are decoded on), a NoCaps-like validation set of 6 images (two per domain,
ten references each), the PCM-Net vocabulary, concept embeddings and token annotation.
The encoders and the judge are replaced by the deterministic fakes of ``fakes.pipeline``.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import nbformat
import numpy as np
import pytest
from PIL import Image

from caption_curation import run as runner
from caption_curation.config import load_config
from caption_curation.context import RunContext
from caption_curation.registry import STAGES
from caption_curation.stages.layout import SPACY_MODEL
from caption_curation.utils.io import read_json
from fakes.paths import REPOSITORY, digests

COLORS = ("red", "blue", "green", "black", "white", "yellow", "brown", "gray")
NOUNS = ("dog", "cat", "car", "bike", "horse", "bird", "boat", "train")
PLACES = ("street", "field", "beach", "park", "kitchen", "road", "river", "yard")
TRAIN, VALIDATION, TEST, NOCAPS = 64, 6, 6, 6
POOL_OFFSET = 6000000
THREADS = 4  # torch threads of the tiny CPU runs (more only wait for each other, see conftest)


def caption(index: int) -> str:
    color, noun, place = COLORS[index % 8], NOUNS[(index // 8) % 8], PLACES[(index * 3) % 8]
    return f"a {color} {noun} on the {place}"


def pool_captions() -> dict[str, str]:
    """Pool image file name -> its caption."""
    return {f"{POOL_OFFSET + index}.jpg": caption(index) for index in range(TRAIN)}


def image(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=95)


def _token_records(texts: dict[str, str], ids: dict[str, int]) -> list[dict]:
    records = []
    for name, text in texts.items():
        tokens = [ids[word] for word in text.split()]
        inputs, targets = np.zeros(20, dtype=np.int64), np.full(20, -1, dtype=np.int64)
        inputs[1 : len(tokens) + 1] = tokens
        targets[: len(tokens)] = tokens
        targets[len(tokens)] = 0
        records.append(
            {
                "image_id": Path(name).stem,
                "tokens_ids": [inputs],
                "target_ids": [targets],
                "clipscore": 0.8,
            }
        )
    return records


def _karpathy(texts: dict[str, str], raw: Path) -> dict:
    images = [
        {
            "filename": f"COCO_train2014_{index:012d}.jpg",
            "split": "train",
            "sentences": [{"raw": text, "tokens": text.split(), "sentid": index}],
        }
        for index, text in enumerate(texts.values())
    ]
    sentence = 1000
    for split, count, offset in (("val", VALIDATION, 0), ("test", TEST, VALIDATION)):
        for number in range(count):
            name = f"COCO_val2014_{offset + number:012d}.jpg"
            image(raw / "coco2014_images/val2014" / name, 1000 + offset + number)
            references = [caption(offset + number + shift) for shift in range(5)]
            images.append(
                {
                    "filename": name,
                    "split": split,
                    "sentences": [
                        {"raw": text, "tokens": text.split(), "sentid": sentence + k}
                        for k, text in enumerate(references)
                    ],
                }
            )
            sentence += 5
    return {"images": images}


def _flickr30k(raw: Path) -> dict:
    """A Flickr30k-like Karpathy release: 6 validation and 6 test images, five references each."""
    images = []
    for split, count, offset in (("val", VALIDATION, 0), ("test", TEST, VALIDATION)):
        for number in range(count):
            name = f"{9000 + offset + number}.jpg"
            image(raw / "flickr30k_images" / name, 7000 + offset + number)
            images.append(
                {
                    "filename": name,
                    "split": split,
                    "sentences": [
                        {"raw": text, "tokens": text.split(), "sentid": 5000 + 5 * number + k}
                        for k, text in enumerate(
                            caption(offset + number + 3 + shift) for shift in range(5)
                        )
                    ],
                }
            )
    return {"images": images}


def _nocaps(raw: Path) -> dict:
    """The official NoCaps annotation layout: images with a domain, ten captions each."""
    domains = ("in-domain", "near-domain", "out-domain")
    images, annotations = [], []
    for number in range(NOCAPS):
        name = f"{number:016x}.jpg"
        image(raw / "nocaps_val/images" / name, 5000 + number)
        images.append(
            {
                "id": number,
                "file_name": name,
                "open_images_id": name[:-4],
                "width": 32,
                "height": 32,
                "domain": domains[number % 3],
            }
        )
        for shift in range(10):
            annotations.append(
                {"image_id": number, "id": 10 * number + shift, "caption": caption(number + shift)}
            )
    return {"images": images, "annotations": annotations}


def replaced(text: str, old: str, new: str) -> str:
    """``text`` with ``old`` replaced by ``new``; a replacement that finds nothing is an error (a
    changed source file must not silently leave the tiny project on the real settings)."""
    assert old in text, f"{old!r} is not in the text any more: update tiny_project.py"
    return text.replace(old, new)


def edit_profile(root: Path, old: str, new: str, name: str = "tiny.toml") -> str:
    """Replace ``old`` by ``new`` in a profile of the tiny project; returns the text before."""
    path = root / "configs" / name
    before = path.read_text(encoding="utf-8")
    path.write_text(replaced(before, old, new), encoding="utf-8")
    return before


def build(root: Path) -> Path:
    """Create the tiny project at ``root`` and return it (the test is skipped when the spaCy model
    is not on this machine)."""
    needed = REPOSITORY / SPACY_MODEL
    if not needed.is_dir():  # a pinned local dependency of this machine
        # all integration tests skip here; a fresh git worktree has no models/
        pytest.skip(f"{needed} is not available (link it into this checkout to run the suite)")
    for name in ("src", "configs", "notebooks", "tools", "sources"):
        shutil.copytree(
            REPOSITORY / name,
            root / name,
            ignore=shutil.ignore_patterns("__pycache__", "machine.toml", "*.pyc"),
        )
    shutil.copy(REPOSITORY / "pyproject.toml", root / "pyproject.toml")
    # the dependency parser of the concept coverage and the element kinds (15 MB), run for real
    shutil.copytree(REPOSITORY / SPACY_MODEL, root / SPACY_MODEL)
    raw = root / "data/raw"
    texts = pool_captions()
    annotations = raw / "sync_annotations/annotations/pcmnet"
    annotations.mkdir(parents=True)
    (annotations / "meta_images.json").write_text(json.dumps(list(texts)))
    (annotations / "meta_gt_captions.json").write_text(json.dumps(texts))
    for index, name in enumerate(texts):
        image(raw / "synthimgcap_coco/split_0_jpg" / name, index)
    words = {word for text in texts.values() for word in text.split()}
    vocabulary = ["UNK", *sorted(words | {"a", "on", "the", "of"})]
    (raw / "pcmnet_assets").mkdir(parents=True)
    (raw / "pcmnet_assets/vocabulary.txt").write_text("\n".join(vocabulary) + "\n")
    ids = {word: position + 1 for position, word in enumerate(vocabulary)}
    tags = np.random.default_rng(7).standard_normal((400, 512)).astype(np.float32)
    tags /= np.linalg.norm(tags, axis=1, keepdims=True)
    embeddings = raw / "pcmnet_assets/coco400_embeddings_ViT-B32_with_ensemble.pickle"
    with embeddings.open("wb") as stream:
        pickle.dump(([f"tag{index}" for index in range(400)], tags), stream)
    (raw / "pcmnet_training_annotations").mkdir(parents=True)
    annotation = raw / "pcmnet_training_annotations/mscoco_caption_anno_train.pkl"
    with annotation.open("wb") as stream:
        pickle.dump(_token_records(texts, ids), stream)
    (raw / "coco_karpathy").mkdir(parents=True)
    (raw / "coco_karpathy/dataset_coco.json").write_text(json.dumps(_karpathy(texts, raw)))
    (raw / "coco_karpathy/dataset_flickr30k.json").write_text(json.dumps(_flickr30k(raw)))
    (raw / "nocaps_val/nocaps_val_4500_captions.json").write_text(json.dumps(_nocaps(raw)))
    catalog = (root / "configs/datasets.toml").read_text()
    catalog = replaced(catalog, "expected_pairs = 542401", f"expected_pairs = {TRAIN}")
    catalog = replaced(
        catalog,
        "validation_images = 5000\ntest_images = 5000",
        f"validation_images = {VALIDATION}\ntest_images = {TEST}",
    )
    catalog = replaced(
        catalog,
        "validation_images = 1014\ntest_images = 1000",
        f"validation_images = {VALIDATION}\ntest_images = {TEST}",
    )
    catalog = replaced(catalog, "validation_images = 4500", f"validation_images = {NOCAPS}")
    (root / "configs/datasets.toml").write_text(catalog)
    (root / "configs/tiny.toml").write_text(TINY_PROFILE)
    subprocess.run(
        [sys.executable, str(root / "tools/prepare_resources.py"), "--only", "index"],
        check=True,
        cwd=root,
    )
    return root


TINY_PROFILE = """[experiment]
study_id = "tiny"
run = "tiny"
min_disk_free_bytes = 1000000000
windows_backing_mount = ""
memory_cgroup = ""
watchdog_min_available_bytes = 268435456
device = "cpu"
smoke = true

[source]
name = "coco"
pool = "released"

[models]
num_workers = 0

[training]
methods = ["sync", "pcmnet"]
seeds = [1234]
windows = 2
precision = "fp32"

[pcmnet]
batch_size = 4
decode_batch_size = 4

[evaluation]
metrics = ["Bleu_4", "CIDEr"]
benchmarks = ["coco", "flickr30k", "nocaps"]
extended_metrics = true

[audit]
arms = ["sync"]
sample_pairs = 24
render_pairs = 8
human_sample_pairs = 8
human_render_pairs = 4

[audit.engine]
batch_rows = 16
"""


# The same project as a formal profile: its own run tree, one arm, no audit, and no smoke, so that
# stage 05 needs a protocol record.
FORMAL_PROFILE = """extends = "tiny.toml"

[experiment]
study_id = "tiny-formal"
smoke = false

[training]
methods = ["sync"]

[audit]
arms = []
"""

CONFIG = "configs/tiny.toml"
FORMAL = "configs/tiny-formal.toml"
SOURCE = "runs/tiny/tiny"


def enter_project(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """This process as a clean user of the tiny project: its root, no GPU, no Toolkit."""
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(root))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("TMPDIR", str(root / "data/interim/tmp"))
    monkeypatch.delenv("RESEARCH_TOOLKIT_ROOT", raising=False)
    monkeypatch.chdir(root)


def readable(stderr: str, tail: int = 2500) -> str:
    """The end of a failed run's stderr without terminal colors (a failed notebook cell prints its
    traceback colored)."""
    return re.sub(r"\x1b\[[0-9;]*m", "", stderr)[-tail:]


def changes(before: dict[str, dict[str, str]], after: dict[str, dict[str, str]]) -> list[str]:
    """The files that differ between two ``Tiny.arm_files`` snapshots (added, removed, changed)."""
    return [
        f"{notebook}/{name}"
        for notebook in sorted(before.keys() | after.keys())
        for name in sorted(before.get(notebook, {}).keys() | after.get(notebook, {}).keys())
        if before.get(notebook, {}).get(name) != after.get(notebook, {}).get(name)
    ]


@dataclass
class Tiny:
    """The tiny project as seen from this process."""

    root: Path

    def stage(self, notebook: str, method: str | None = None) -> Path:
        """A stage directory of the run tree, built by the runner's own helper (the stages that
        depend on the captioner have it as a level; the tiny profile trains PCM-Net)."""
        name = next(spec.name for spec in STAGES if spec.notebook == notebook)
        context = RunContext(self.root, load_config(self.root / CONFIG), "prepare")
        return context.stage_directory(name, method)

    def receipt(self, notebook: str, method: str | None = None) -> dict:
        return read_json(self.stage(notebook, method) / "receipt.json")

    def arm_files(self, method: str) -> dict[str, dict[str, str]]:
        """The digests of every per-arm directory of ``method`` (stages 04 to 07)."""
        return {
            notebook: digests(self.stage(notebook, method))
            for notebook in ("04_pairing", "05_training", "06_evaluation", "07_audit")
        }

    def judge_records(self) -> dict[str, str]:
        """The digests of the shared Q-Judger rating shards of the source."""
        records = digests(self.stage("07_audit") / "judge/records")
        return {name: digest for name, digest in records.items() if name.endswith(".jsonl")}

    def run(self, *arguments: str, config: str = CONFIG) -> None:
        """The runner in this process (python engine, model fakes installed)."""
        assert runner.main(["--engine", "python", "--config", config, *arguments]) == 0

    def notebook(self, *arguments: str) -> None:
        """The runner in a fresh process with the notebook engine and no fakes: the stage
        notebook executes in a kernel of this interpreter on the clone's ``src``."""
        environment = {
            key: value
            for key, value in os.environ.items()
            if key not in ("RESEARCH_TOOLKIT_ROOT", "PYTHONPATH")
        }
        environment.update(
            PYTHONPATH=str(self.root / "src"),
            CAPTION_CURATION_ROOT=str(self.root),
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS=str(THREADS),
            OPENBLAS_NUM_THREADS=str(THREADS),
        )
        completed = subprocess.run(
            [sys.executable, "-m", "caption_curation.run", "--config", CONFIG, *arguments],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        assert completed.returncode == 0, readable(completed.stderr)

    def executed(self, notebook: str, method: str | None = None) -> list[Path]:
        return sorted((self.stage(notebook, method) / "notebooks").glob(f"{notebook}-*.ipynb"))

    def executed_code_cells(self, notebook: str, method: str | None = None) -> list:
        """The code cells of the latest executed notebook of a stage, after checking that it ran:
        none skipped (a stale notebook or a failing display cell fails here), none with an error."""
        executed = self.executed(notebook, method)
        assert executed, (notebook, method)
        cells = nbformat.read(executed[-1], as_version=4).cells
        code = [cell for cell in cells if cell.cell_type == "code"]
        assert all(cell.execution_count for cell in code), (notebook, method)
        assert not any(output.output_type == "error" for cell in code for output in cell.outputs)
        return code
