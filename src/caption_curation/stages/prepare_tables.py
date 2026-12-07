"""The tables of the prepare stage that its notebook shows."""

from __future__ import annotations

import pandas as pd


def environment_series(environment: dict) -> pd.Series:
    """GPU, driver stack and package versions of the environment record as one Series."""
    gib = environment.get("vram_bytes", 0) / 1024**3
    values = {
        "python": environment["python"],
        "platform": environment["platform"],
        "cuda available": environment["cuda"],
        "gpu": environment.get("gpu"),
        "vram (GiB)": round(gib, 1) if gib else None,
        "torch CUDA": environment.get("torch_cuda"),
        "java": environment["java"],
        **{f"package {name}": version for name, version in environment["packages"].items()},
    }
    return pd.Series(values, name="runtime identity", dtype=object)


def snapshot_table(environment: dict) -> pd.DataFrame:
    """The pinned model snapshots: which stage needs each and whether it is on disk."""
    table = pd.DataFrame(environment["model_snapshots"])
    table["revision"] = table["revision"].str[:12]
    return table.rename(columns={"present": "on disk", "needed_by": "needed by"})


def benchmark_table(benchmarks: dict) -> pd.DataFrame:
    """Every prepared benchmark split with its size; NoCaps also lists the sizes of its subsets."""
    rows = []
    for dataset, splits in benchmarks.items():
        for split, metadata in splits.items():
            subsets = metadata.get("subset_counts") or {}
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "images": metadata["image_count"],
                    "subsets": ", ".join(f"{name} {count:,}" for name, count in subsets.items()),
                }
            )
    return pd.DataFrame(rows)


def assets_table(assets: dict) -> pd.DataFrame:
    """The prepared resources (the stage's ``assets.json``) as a one-column table."""
    return pd.Series(assets, name="assets", dtype=object).to_frame()
