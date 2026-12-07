"""Fetch a pinned Hugging Face snapshot from a domestic mirror into an offline Hugging Face cache.

    python tools/fetch_hf_snapshot.py REPO_ID --revision COMMIT [--mirror modelscope]
        [--mirror-repo ORG/NAME] [--include GLOB ...] [--skip PREFIX ...] [--connections 16]

The Hugging Face API supplies the commit, sizes and the hashes that define identity (LFS SHA-256 for
large files, git blob SHA-1 for small ones). Bytes come from the mirror (``--mirror-repo`` when the
mirror publishes the repository under another name) and are accepted only when they match those
hashes, so the cache is byte-identical to the pinned snapshot; a file the mirror lacks is fetched
from Hugging Face itself. Layout: blobs/<hash>, snapshots/<commit>/<path> -> blob, refs/main. Large
files use tools/ranged_download.py (resumable, multi-connection).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIRRORS = {"modelscope": "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"}
HUGGING_FACE = "https://huggingface.co/{repo}/resolve/{revision}/{path}"


def hf_listing(repo: str, revision: str | None) -> dict:
    url = f"https://huggingface.co/api/models/{repo}" + (
        f"/revision/{revision}" if revision else ""
    )
    with urllib.request.urlopen(url + "?blobs=true", timeout=60) as response:
        return json.load(response)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def reachable(url: str) -> bool:
    """Whether ``url`` serves the file (a server error other than not-found counts as yes, an
    unreachable host as no)."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(request, timeout=60):
            return True
    except urllib.error.HTTPError as error:
        return error.code not in (404, 410)
    except urllib.error.URLError:
        return False


def fetch_small(urls: list[str], identity: str, blob: Path) -> str:
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
        except urllib.error.URLError:
            continue
        if git_blob_sha1(data) == identity:
            temporary = blob.with_suffix(".part")
            temporary.write_bytes(data)
            os.replace(temporary, blob)
            return url
    raise SystemExit(f"No source returned the git blob {identity}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("--revision", help="pinned commit (default: the current main)")
    parser.add_argument("--mirror", default="modelscope", choices=sorted(MIRRORS))
    parser.add_argument("--mirror-repo", help="repository name on the mirror (default: REPO_ID)")
    parser.add_argument("--skip", action="append", default=["assets/"])
    parser.add_argument(
        "--include", action="append", default=[], help="file globs to keep (default: all)"
    )
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--cache", default=str(ROOT / "models/huggingface"))
    args = parser.parse_args()
    listing = hf_listing(args.repo, args.revision)
    commit = listing["sha"]
    if args.revision and commit != args.revision:
        raise SystemExit(f"Hugging Face resolved {commit}, not the pinned {args.revision}")
    mirror_repo = args.mirror_repo or args.repo
    base = Path(args.cache) / ("models--" + args.repo.replace("/", "--"))
    blobs, snapshot = base / "blobs", base / "snapshots" / commit
    blobs.mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    (base / "refs").mkdir(exist_ok=True)
    (base / "refs/main").write_text(commit)
    record = {
        "repo": args.repo,
        "commit": commit,
        "mirror": args.mirror,
        "mirror_repo": mirror_repo,
        "license": listing.get("cardData", {}).get("license"),
        "files": [],
    }
    for sibling in listing["siblings"]:
        name, size = sibling["rfilename"], sibling.get("size") or 0
        if any(name.startswith(prefix) for prefix in args.skip):
            continue
        if args.include and not any(fnmatch.fnmatchcase(name, pattern) for pattern in args.include):
            continue
        mirror_url = MIRRORS[args.mirror].format(repo=mirror_repo, path=name)
        origin_url = HUGGING_FACE.format(repo=args.repo, revision=commit, path=name)
        lfs = sibling.get("lfs")
        identity = lfs["sha256"] if lfs else sibling["blobId"]
        blob = blobs / identity
        source = "cached"
        if not blob.exists():
            if lfs:
                source = mirror_url if reachable(mirror_url) else origin_url
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tools/ranged_download.py"),
                        source,
                        str(blob),
                        "--sha256",
                        identity,
                        "--connections",
                        str(args.connections),
                    ],
                    check=True,
                )
            else:
                source = fetch_small([mirror_url, origin_url], identity, blob)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(blob, link.parent))
        record["files"].append(
            {
                "path": name,
                "size": size,
                "identity": identity,
                "source": source,
                "kind": "sha256" if lfs else "git-blob-sha1",
            }
        )
        print("ok", name, size, source, flush=True)
    (base / "snapshot-fetch.json").write_text(json.dumps(record, indent=2) + "\n")
    print("snapshot", commit, "files", len(record["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
