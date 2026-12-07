"""Tables keep every column on disk, the catalog reads each inventory once, and a Karpathy release
is read and hashed once for all its splits."""

from __future__ import annotations

from pathlib import Path

from caption_curation.data.tables import (
    CAPTION_FIELDS,
    IMAGE_FIELDS,
    CaptionTable,
    ImageTable,
    caption_record,
    image_record,
    write_caption_rows,
    write_image_rows,
)
from caption_curation.utils.io import read_json, read_jsonl


def test_tables_write_every_column_and_load_the_read_ones(tmp_path: Path) -> None:
    captions = [
        caption_record(f"caption:{i}", f"text {i}", "ns", str(i), "v", None) for i in range(3)
    ]
    images = [
        image_record(
            f"image:{i}",
            f"p/{i}.jpg",
            "0" * 64,
            split="train",
            namespace="ns",
            key=str(i),
            version="v",
            caption_row=i,
            origin="pool",
        )
        for i in range(3)
    ]
    write_caption_rows(tmp_path, captions, metadata={"pool": "released"})
    write_image_rows(tmp_path, images, metadata={"pool": "released"})
    assert [list(row) for row in read_jsonl(tmp_path / "captions.jsonl")] == [
        list(CAPTION_FIELDS)
    ] * 3
    assert list(next(read_jsonl(tmp_path / "images.jsonl"))) == list(IMAGE_FIELDS)
    assert read_json(tmp_path / "metadata.json")["images"] == {"count": 3, "pool": "released"}
    table = CaptionTable.load(tmp_path)
    assert table.ids == [row["caption_id"] for row in captions] and len(table) == 3
    pool = ImageTable.load(tmp_path)
    assert pool.paths == ["p/0.jpg", "p/1.jpg", "p/2.jpg"]
    assert pool.caption_rows.tolist() == [0, 1, 2]
