"""The entity vocabularies and the CLIP prompt templates of the ViECap captioner.

The class-name lists are the released ones (``data/raw/viecap_vocabulary/``, origin and SHA-256
in its SOURCES.json): VGOI (1,848 names, the retrieval vocabulary of every test set except COCO),
COCO (80 names) and Open Images (601 display names). Every vocabulary is returned as a tuple of
unique, lower-case, singular names in a fixed order; the position of a name is its vocabulary
index everywhere else (entity ids of a caption, rows of the entity bank). The fourth list, the
single-word Visual Genome objects (17,069 names, ``vg_objects``), is no retrieval vocabulary: it
is the vocabulary of the training filter (``data.viecap_entities``). The prompt templates
are the seven of the release's ``generating_prompt_ensemble.py``, written here because they are
code, not data.
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..utils.integrity import require
from ..utils.io import read_json

VOCABULARY_FILES = {
    "vgoi": "vieacp_release_vgcocooiobjects_v1_class2ind.json",
    "coco80": "vieacp_release_coco_categories.json",
    "openimages": "vieacp_release_oidv7-class-descriptions-boxable.csv",
    "vg_objects": "viecap_release_visual_genome_objects.json",
}
PLACEHOLDER = "{}"
# The prompt ensemble of the release (generating_prompt_ensemble.py, lines 14-22): each class name
# is written into all of them and the unit CLIP text vectors are averaged (see
# ``retrieval.entity_bank``).
PROMPT_TEMPLATES = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)


def vocabulary_path(name: str, directory: Path | str) -> Path:
    """The file of the vocabulary ``name`` (one of ``VOCABULARY_FILES``)."""
    require(
        name in VOCABULARY_FILES,
        f"Unknown entity vocabulary {name!r}",
        repair=f"Use one of {tuple(VOCABULARY_FILES)}",
    )
    return Path(directory) / VOCABULARY_FILES[name]


def load_vocabulary(name: str, directory: Path | str) -> tuple[str, ...]:
    """The class names of the vocabulary ``name``, lower-case, in index order.

    VGOI is a name -> 1-based index map and is returned sorted by that index; the COCO list, the
    Visual Genome objects and the Open Images display names keep the order of their files. Names
    are lower-cased with single spaces; a duplicate after that cleaning is an error.
    """
    path = vocabulary_path(name, directory)
    require(path.is_file(), f"The vocabulary file {path} is missing", repair="Restore data/raw")
    if name == "vgoi":
        indices = read_json(path)
        require(
            sorted(indices.values()) == list(range(1, len(indices) + 1)),
            f"The VGOI indices of {path} are not 1..{len(indices)}",
            repair="Fetch the vocabulary again (SOURCES.json lists the origin)",
        )
        raw = [entry for entry, _ in sorted(indices.items(), key=lambda item: item[1])]
    elif name in ("coco80", "vg_objects"):
        raw = read_json(path)
    else:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        require(
            rows[0] == ["LabelName", "DisplayName"],
            f"{path} does not have the Open Images header",
            repair="Fetch the vocabulary again (SOURCES.json lists the origin)",
        )
        raw = [row[1] for row in rows[1:]]
    names = tuple(" ".join(entry.lower().split()) for entry in raw)
    require(
        all(names) and len(set(names)) == len(names),
        f"The vocabulary {path} has an empty or a duplicate name",
        repair="Fetch the vocabulary again (SOURCES.json lists the origin)",
    )
    return names
