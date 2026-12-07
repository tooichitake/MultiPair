"""Join the human exports of several arms into one blind panel (CPU only).

    python tools/merge_human_panels.py --config configs/coco.toml [--method m ...]

Each arm's audit writes ``07_audit/<arm>/human/`` (a shuffled panel of its distinct pairs) and
``07_audit/<arm>/key/`` (its key). A rater who should not know the arm gets this joined panel
instead: a pair several arms use is exported once, the images are renamed by item number again and
the order is shuffled again. Writes ``07_audit/human/{panel.csv,images/}`` for the raters and
``07_audit/key/{key.json,summary.json}`` for the analyst (the key directory never goes to a rater).
A joined panel that a rater has already filled in is never overwritten (the tool refuses; move the
old panel and key away first). Without ``--method`` every arm of ``[audit] arms`` whose
export exists is joined.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from caption_curation.audit.human import key_directory, merge_human_exports  # noqa: E402
from caption_curation.context import load_project_config  # noqa: E402
from caption_curation.utils.env import resolve  # noqa: E402
from caption_curation.utils.io import write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    config = load_project_config(args.config, ROOT)
    audit = config.run_directory(ROOT) / "07_audit"
    arms = args.method or list(config.audit.arms)
    exports = {
        arm: audit / arm / "human"
        for arm in arms
        if (key_directory(audit / arm / "human") / "key.json").is_file()
    }
    if not exports:
        print("no arm has a human export yet", file=sys.stderr)
        return 1
    output = audit / "human"
    summary = merge_human_exports(
        output, exports, config.audit.seed + 3, lambda path: resolve(ROOT, path)
    )
    write_json(key_directory(output) / "summary.json", summary)  # not in the rater folder
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
