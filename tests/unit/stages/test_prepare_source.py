"""Stage 01 reads the released pool and the decoder tokens of the source named by ``[source] name``,
not of the first benchmark of ``[evaluation] benchmarks`` (``profile_validation`` requires the two
to agree; the stage does not rely on the order of a list)."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.config import Config
from caption_curation.context import RunContext
from caption_curation.ingest.initial_pool import InitialPool
from caption_curation.metrics.word_lists import COCO_CATEGORIES
from caption_curation.stages import prepare
from caption_curation.utils.io import read_json
from fakes.profiles import changed

CATEGORY = "tables/category_share.json"
OPTIONS = {
    "sync_synthimgcap": {
        "coco": {"original_tokens_key": "coco-tokens", "original_tokens_file": "coco.pkl"},
        "flickr30k": {"original_tokens_key": "flickr-tokens", "original_tokens_file": "f.pkl"},
    }
}


class FakeCatalog:
    def find(self, key: str, name: str) -> Path:
        return Path(f"{key}/{name}")


def flickr30k_source_with_coco_first(tmp_path: Path) -> RunContext:
    """The probe of the review: a Flickr30k source whose benchmark list starts with COCO (a profile
    ``validate`` refuses; the functions below are called without it)."""
    config = changed(Config(), "source", name="flickr30k")
    config = changed(config, "evaluation", benchmarks=("coco", "flickr30k"))
    assert config.own_benchmark == "coco"
    return RunContext(tmp_path, config, "prepare")


def test_the_released_pool_is_the_one_of_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    monkeypatch.setattr(
        prepare, "released_initial_pool", lambda catalog, options, name: asked.append(name)
    )
    prepare.build_pool(flickr30k_source_with_coco_first(tmp_path), FakeCatalog(), OPTIONS)
    assert asked == ["flickr30k"]


def test_the_tokens_are_the_ones_of_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []
    monkeypatch.setattr(
        prepare, "id_aligned_token_arrays", lambda *args: used.append(("flickr30k", args[2]))
    )
    monkeypatch.setattr(
        prepare, "official_token_arrays", lambda *args: used.append(("coco", args[2]))
    )
    ctx = flickr30k_source_with_coco_first(tmp_path)
    prepare.build_tokens(ctx, FakeCatalog(), OPTIONS, [], Path("vocabulary.txt"), None)
    assert used == [("flickr30k", Path("flickr-tokens/f.pkl"))]
    used.clear()
    coco = RunContext(tmp_path, changed(Config(), "source", name="coco"), "prepare")
    prepare.build_tokens(coco, FakeCatalog(), OPTIONS, [], Path("vocabulary.txt"), None)
    assert used == [("coco", Path("coco-tokens/coco.pkl"))]


def test_the_category_share_counts_the_captions_that_mention_each_coco_object(
    tmp_path: Path,
) -> None:
    ctx = RunContext(tmp_path, Config(), "prepare")
    texts = ["a dog on a couch", "two dogs", "a cat", "the sky", "a dog and a cat"]
    pool = InitialPool([{"text": text} for text in texts], [], {})
    prepare.write_category_share(ctx, pool)
    record = read_json(ctx.output / CATEGORY)
    assert record["captions"] == 5 and list(record["categories"]) == list(COCO_CATEGORIES)
    assert record["categories"]["dog"] == {"captions": 3, "share": 3 / 5}
    assert record["categories"]["cat"] == {"captions": 2, "share": 2 / 5}
    assert record["categories"]["couch"]["captions"] == 1
    assert record["categories"]["person"] == {"captions": 0, "share": 0.0}
