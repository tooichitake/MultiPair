"""Read the Visual Genome objects of the ViECap release into ``data/raw/viecap_vocabulary``.

    python tools/fetch_viecap_objects.py [--output-directory DIR] [--url URL]

Reads the member ``vocabulary/all_objects_attributes_relationships.pickle`` out of the release
archive by HTTP range (the archive is 909 MB, the member 3.5 MB compressed to 1.4 MB), reads the
pickle with ``ingest.viecap_objects`` (no code can run), writes the sorted single-word objects as
``viecap_release_visual_genome_objects.json`` and records the member, the derivation and both
SHA-256 in ``SOURCES.json`` of the directory. An existing file is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caption_curation.ingest.viecap_objects import single_word_objects  # noqa: E402

URL = "https://github.com/FeiElysia/ViECap/releases/download/checkpoints/annotations.zip"
MEMBER = "vocabulary/all_objects_attributes_relationships.pickle"
MEMBER_SHA256 = "718e8d9ceedc5ef66f371656d31746df4a837d8da0198c47e6a8b0b70dcde851"
OUTPUT = "viecap_release_visual_genome_objects.json"
DERIVATION = (
    "the set ['objects']['joint'] of the pickle (read with ingest.viecap_objects: only builtins "
    "set, dict, list, str), then the entries of one word, lower-cased and stripped, sorted: "
    "load_visual_genome_entities(path, all_entities=False) of the release's load_annotations.py"
)


class RangeFile(io.RawIOBase):
    """A read-only seekable file over a URL that serves byte ranges."""

    def __init__(self, url: str) -> None:
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            self.url = response.url  # the redirect target stays valid for a while
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.position = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self.position, self.size)[whence]
        self.position = base + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b""
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{self.position + size - 1}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        self.position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-directory", default=str(ROOT / "data/raw/viecap_vocabulary"))
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    directory = Path(args.output_directory)
    target = directory / OUTPUT
    if target.exists():
        raise SystemExit(f"{target} exists; it is never overwritten")
    with zipfile.ZipFile(io.BufferedReader(RangeFile(args.url), buffer_size=1 << 20)) as archive:
        member = archive.read(MEMBER)
    digest = hashlib.sha256(member).hexdigest()
    if digest != MEMBER_SHA256:  # the pickle is not read before its bytes are the known ones
        raise SystemExit(f"{MEMBER} has SHA-256 {digest}, not the recorded {MEMBER_SHA256}")
    names = single_word_objects(member)
    payload = (json.dumps(names, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    record = {
        "member": MEMBER,
        "member_bytes": len(member),
        "member_sha256": digest,
        "derivation": DERIVATION,
        "count": len(names),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "made_by": "tools/fetch_viecap_objects.py",
    }
    sources = directory / "SOURCES.json"
    if sources.is_file():
        content = json.loads(sources.read_text(encoding="utf-8"))
        content["members"][OUTPUT] = record
        sources.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
