"""Resumable multi-connection ranged download with optional SHA-256 verification (stdlib only).

Usage: python tools/ranged_download.py URL DEST [--sha256 HEX] [--connections 16] [--chunk-mb 64]
    [--prefix-bytes N]
``--prefix-bytes`` declares that DEST already holds that many valid leading bytes (e.g. from an
interrupted sequential download). Progress is kept in DEST + '.parts.json'; rerun the same command
to resume. Without ``--sha256`` the digest is printed and not checked. Exit status: 0 done (and
matching), 3 digest mismatch, other nonzero values a failed download (for example a server
without range support).
"""

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def total_size(url):
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Range"].split("/")[1])


def fetch(url, fd, start, end, retries=8):
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                position = start
                while position <= end:
                    block = response.read(min(1 << 20, end - position + 1))
                    if not block:
                        raise OSError("short read")
                    os.pwrite(fd, block, position)
                    position += len(block)
            return
        except Exception:
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"chunk {start}-{end} failed after {retries} attempts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("dest")
    parser.add_argument("--sha256", help="expected SHA-256 (hex); omitted: not checked")
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=64)
    parser.add_argument("--prefix-bytes", type=int, default=0)
    args = parser.parse_args()
    dest, chunk = Path(args.dest), args.chunk_mb * 1024 * 1024
    size = total_size(args.url)
    parts = Path(str(dest) + ".parts.json")
    done = set(json.loads(parts.read_text())) if parts.exists() else set()
    if args.prefix_bytes and not dest.exists():
        raise SystemExit("--prefix-bytes requires DEST to already hold the valid prefix")
    done |= {
        index for index in range(size // chunk + 1) if (index + 1) * chunk <= args.prefix_bytes
    }
    if not dest.exists():
        with dest.open("wb") as stream:
            stream.truncate(size)
    fd = os.open(dest, os.O_RDWR)
    if os.fstat(fd).st_size < size:
        os.ftruncate(fd, size)
    count = (size + chunk - 1) // chunk
    todo = [i for i in range(count) if i not in done]
    print(f"size {size:,} bytes; {len(done)} chunks done, {len(todo)} to go", flush=True)
    lock, started, finished = threading.Lock(), time.time(), [0]

    def job(index):
        start = index * chunk
        end = min(size, start + chunk) - 1
        fetch(args.url, fd, start, end)
        with lock:
            done.add(index)
            finished[0] += end - start + 1
            parts.write_text(json.dumps(sorted(done)))
            rate = finished[0] / max(1, time.time() - started)
            print(f"chunk {index} ok; {len(done)}/{count}; {rate / 1e6:.2f} MB/s", flush=True)

    with ThreadPoolExecutor(args.connections) as pool:
        list(pool.map(job, todo))
    digest = hashlib.sha256()
    with dest.open("rb") as stream:
        while block := stream.read(1 << 24):
            digest.update(block)
    if args.sha256 is None:
        print("sha256", digest.hexdigest(), "(not checked)", flush=True)
        raise SystemExit(0)
    ok = digest.hexdigest() == args.sha256
    print("sha256", digest.hexdigest(), "MATCH" if ok else "MISMATCH", flush=True)
    raise SystemExit(0 if ok else 3)


if __name__ == "__main__":
    main()
