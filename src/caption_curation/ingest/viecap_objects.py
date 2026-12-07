"""The Visual Genome objects of the ViECap release: a pickle read without trust, kept as a list.

The release ships its training-filter vocabulary as ``vocabulary/all_objects_attributes_
relationships.pickle``, a nested dict of sets of strings. A pickle can run code when it is loaded,
so it is read here with an unpickler that knows nothing but the builtin ``set``, ``dict``,
``list`` and ``str``; any other global stops the read. The objects the training filter uses are
``['objects']['joint']`` without the entries of more than one word, lower-cased and stripped and
sorted, exactly what ``load_annotations.py::load_visual_genome_entities(path, all_entities=False)``
returns. The package reads that list from a JSON file (``data.viecap_vocabulary``), made once by
``tools/fetch_viecap_objects.py``.
"""

from __future__ import annotations

import builtins
import io
import pickle

PLAIN_TYPES = frozenset({"set", "dict", "list", "str"})


class PlainUnpickler(pickle.Unpickler):
    """An unpickler that builds only builtin sets, dicts, lists and strings."""

    def find_class(self, module: str, name: str) -> type:
        if module != "builtins" or name not in PLAIN_TYPES:
            raise pickle.UnpicklingError(f"The pickle asks for {module}.{name}, which is refused")
        return getattr(builtins, name)


def single_word_objects(pickled: bytes) -> list[str]:
    """The sorted single-word objects of the release's Visual Genome pickle."""
    tables = PlainUnpickler(io.BytesIO(pickled)).load()
    joint = tables["objects"]["joint"]
    return sorted(entry.lower().strip() for entry in joint if len(entry.split()) == 1)
