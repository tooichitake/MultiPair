"""``evaluation.splits``: the feature arrays of a split are opened once, however often a fit
decodes it."""

from __future__ import annotations

from caption_curation.evaluation.splits import EvalSplit
from fakes.vectors import features


class CountingStore:
    """A feature store that records which arrays were opened."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def __getitem__(self, name: str):
        self.opened.append(name)
        return features(3, seed=len(self.opened))


def test_the_arrays_of_a_split_are_opened_once() -> None:
    store = CountingStore()
    split = EvalSplit("coco", ["a", "b", "c"], {}, None, store)
    assert store.opened == []  # nothing is opened before a decode asks for it
    first = split.clip_global
    assert split.clip_global is first and split.clip_global is first
    patches = split.clip_patches
    assert split.clip_patches is patches
    assert store.opened == ["clip_global", "clip_patches"]
