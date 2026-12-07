"""The Visual Genome objects of the ViECap release: a pickle read without running its code."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pytest

from caption_curation.ingest.viecap_objects import single_word_objects
from fakes import viecap_release

JOINT = {"Dog", " cat ", "traffic light", "TV", "tennis racket", "a", "", "ice  cream", "bus"}


def tables(joint: set[str]) -> dict:
    return {
        "relationships": {"vg": {"on"}, "joint": {"on"}},
        "attributes": {"vg": {"red"}, "joint": {"red"}},
        "objects": {"gqa": {"dog"}, "vg": set(joint), "joint": set(joint)},
    }


def test_the_objects_are_the_sorted_single_word_entries_as_the_release_loads_them(
    tmp_path: Path,
) -> None:
    path = tmp_path / "all_objects_attributes_relationships.pickle"
    path.write_bytes(pickle.dumps(tables(JOINT), protocol=4))
    expected = viecap_release.load_visual_genome_entities(str(path), all_entities=False)
    assert single_word_objects(path.read_bytes()) == expected
    assert expected == ["a", "bus", "cat", "dog", "tv"]  # two-word entries and "" are gone


class Hostile:
    def __reduce__(self):
        return (os.getcwd, ())


@pytest.mark.parametrize("payload", [Hostile(), {"objects": {"joint": {Hostile()}}}])
def test_a_pickle_that_asks_for_anything_but_plain_containers_is_refused(payload) -> None:
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        single_word_objects(pickle.dumps(payload))
