"""Project paths, disk-space admission, persistent compiler caches and runtime identity."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from functools import lru_cache
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import Any

from .integrity import warn

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def toolchain_environment(prefix: Path | None = None) -> dict[str, str]:
    """``PATH``, ``CC`` and ``CXX`` for torch.compile / Triton builds in this environment.

    Processes are started with the environment's interpreter by absolute path (no conda
    activation), so the conda compilers (``x86_64-conda-linux-gnu-cc``) are not on ``PATH`` and
    Triton's first kernel build fails with "Failed to find C compiler". The vLLM worker sets the
    same variables (``vlm.engine.worker_environment``).
    """
    prefix = Path(sys.prefix) if prefix is None else prefix
    variables = {"PATH": str(prefix / "bin") + os.pathsep + os.environ.get("PATH", "")}
    compilers = (("CC", "x86_64-conda-linux-gnu-cc"), ("CXX", "x86_64-conda-linux-gnu-c++"))
    for name, compiler in compilers:
        if (prefix / "bin" / compiler).is_file() and not os.environ.get(name):
            variables[name] = str(prefix / "bin" / compiler)
    return variables


def project_root(start: Path | str | None = None) -> Path:
    """The checkout root: ``$CAPTION_CURATION_ROOT``, else the nearest parent with our pyproject."""
    configured = os.environ.get("CAPTION_CURATION_ROOT")
    if configured:
        return Path(configured).resolve()
    for candidate in (Path(start or Path.cwd()).resolve(), PACKAGE_ROOT):
        for directory in (candidate, *candidate.parents):
            pyproject = directory / "pyproject.toml"
            if pyproject.is_file() and 'name = "caption-curation"' in pyproject.read_text(
                encoding="utf-8"
            ):
                return directory
    raise FileNotFoundError("Cannot locate the project root; set CAPTION_CURATION_ROOT")


# Top-level directories of the project: an absolute path a record wrote under an earlier project
# root (the root was renamed on 2026-10-28) is found again under the current one.
PROJECT_DIRECTORIES = frozenset(
    {"data", "runs", "models", "configs", "notebooks", "protocols", "research", "src", "tests"}
)


def resolve(root: Path, relative: str | Path) -> Path:
    """A project-relative POSIX path resolved under ``root``. An absolute path passes through when
    it exists; one written under an earlier project root resolves to the same project-relative
    path under ``root`` (from its first top-level project directory)."""
    text = str(relative)
    if Path(text).is_absolute():
        path = Path(text)
        if path.exists():
            return path
        parts = PurePosixPath(text).parts
        for index, part in enumerate(parts[1:], start=1):
            if part in PROJECT_DIRECTORIES and root.joinpath(*parts[index:]).exists():
                return root.joinpath(*parts[index:])
        return path
    parts = PurePosixPath(text).parts
    if not parts or ".." in parts or "\\" in text:
        raise ValueError(f"Not a safe project-relative path: {text!r}")
    return root.joinpath(*parts)


def snapshot_directory(cache_directory: Path, model_id: str, revision: str) -> Path:
    """Where the Hugging Face cache layout keeps a pinned snapshot (it may not exist)."""
    return cache_directory / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


def relative_to_root(root: Path, path: Path | str) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# --------------------------------------------------------------------------------------------------
# Disk space
# --------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def wsl_backing_mount() -> Path | None:
    """The Windows volume that backs this WSL distribution's virtual disk, if any."""
    if "microsoft" not in platform.release().lower():
        return None
    executable = shutil.which("powershell.exe")
    distribution = os.environ.get("WSL_DISTRO_NAME")
    if not executable or not distribution:
        return None
    command = (
        r"Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss | "
        r"ForEach-Object { Get-ItemProperty $_.PSPath | "
        r"Select-Object DistributionName,BasePath } | ConvertTo-Json -Compress"
    )
    try:
        observed = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", command],
            text=True,
            capture_output=True,
            timeout=20,
            check=True,
        )
        entries = json.loads(observed.stdout.lstrip("﻿"))
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    entries = entries if isinstance(entries, list) else [entries]
    matches = [entry for entry in entries if entry.get("DistributionName") == distribution]
    if len(matches) != 1:
        return None
    drive = re.match(r"^([A-Za-z]):[\\/]", matches[0]["BasePath"].removeprefix("\\\\?\\"))
    mount = Path("/mnt") / drive[1].lower() if drive else None
    return mount if mount is not None and mount.is_mount() else None


def disk_report(path: Path | str, backing_mount: str = "auto") -> dict[str, Any]:
    """Free bytes of the filesystem holding ``path`` and, on WSL, of the Windows backing volume."""
    target = Path(path).resolve()
    while not target.exists():
        target = target.parent
    report: dict[str, Any] = {"path": str(target), "free_bytes": shutil.disk_usage(target).free}
    mount = (
        wsl_backing_mount()
        if backing_mount == "auto"
        else (Path(backing_mount) if backing_mount else None)
    )
    if mount is not None and target.stat().st_dev == Path("/").stat().st_dev:
        report["backing_mount"] = str(mount)
        report["backing_free_bytes"] = shutil.disk_usage(mount).free
    return report


def require_disk(
    path: Path | str,
    *,
    reserve_bytes: int,
    expected_write_bytes: int = 0,
    backing_mount: str = "auto",
) -> dict[str, Any]:
    """Refuse a write that would leave less than ``reserve_bytes`` free on either side."""
    report = disk_report(path, backing_mount)
    free = min(report["free_bytes"], report.get("backing_free_bytes", report["free_bytes"]))
    if free - expected_write_bytes < reserve_bytes:
        raise OSError(
            f"Disk reserve would be violated: {free / 1e9:.1f} GB free, "
            f"{expected_write_bytes / 1e9:.1f} GB to write, {reserve_bytes / 1e9:.1f} GB reserve "
            f"({report})"
        )
    return {**report, "reserve_bytes": reserve_bytes, "expected_write_bytes": expected_write_bytes}


# --------------------------------------------------------------------------------------------------
# Compiler caches and runtime identity
# --------------------------------------------------------------------------------------------------


def compile_cache_environment() -> dict[str, str]:
    """Persistent Inductor/Triton caches outside /tmp; explicitly set variables win."""
    base = Path(
        os.environ.get("CAPTION_CURATION_COMPILE_CACHE")
        or Path.home() / ".cache/caption-curation/compile"
    )
    values = {
        "TORCHINDUCTOR_CACHE_DIR": str(base / "inductor"),
        "TRITON_CACHE_DIR": str(base / "triton"),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
    }
    applied = {}
    for name, value in values.items():
        if name not in os.environ:
            os.environ[name] = value
            applied[name] = value
            if name.endswith("_DIR"):
                Path(value).mkdir(parents=True, exist_ok=True)
    return applied


PACKAGES = (
    "numpy",
    "torch",
    "torchvision",
    "transformers",
    "open-clip-torch",
    "timm",
    "sentence-transformers",
    "diffusers",
    "numba",
    "pycocoevalcap",
    "vllm",
)


# What counts as the code of a run: a stage executes its notebook, the tools seed a run, the
# profiles and the protocol record decide what it does.
CODE_PATHS = ("src", "configs", "protocols", "notebooks", "tools")


def git_output(root: Path, *args: str) -> str | None:
    """Standard output of ``git -C root args`` without its final newline; None when git is
    missing, ``root`` is no repository or the command fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.rstrip("\n")


def tracked_changes(root: Path) -> list[str] | None:
    """The tracked files of ``CODE_PATHS`` that differ from the last commit (staged, modified or
    deleted), as the lines of ``git status --porcelain``; untracked files do not count. None where
    git cannot be asked."""
    status = git_output(root, "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    return None if status is None else status.splitlines()


def untracked(root: Path, paths: Iterable[Path]) -> list[str] | None:
    """Those of ``paths`` (files below ``root``) that git does not track, as paths from ``root``; a
    path outside ``root`` counts as untracked. None where git cannot be asked."""
    base = Path(root).resolve()
    inside, outside = [], []
    for path in paths:
        try:
            inside.append(Path(path).resolve().relative_to(base).as_posix())
        except ValueError:
            outside.append(str(path))
    listed = git_output(root, "ls-files", "--", *inside) if inside else ""
    if listed is None:
        return None
    tracked = set(listed.splitlines())
    return [*(path for path in inside if path not in tracked), *outside]


def source_tree(root: Path) -> dict[str, Any]:
    """A hash of the package sources and prompt files (small files only; the code a run executes)
    and their number: ``{"source_tree_sha256", "source_files"}``."""
    digest, count = hashlib.sha256(), 0
    package = Path(root) / "src" / "caption_curation"
    for path in sorted(package.rglob("*")) if package.is_dir() else []:
        if path.is_file() and path.suffix in {".py", ".txt", ".toml", ".json"}:
            if "__pycache__" in path.parts:
                continue
            digest.update(str(path.relative_to(package)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            count += 1
    return {"source_tree_sha256": digest.hexdigest(), "source_files": count}


def source_identity(root: Path) -> dict[str, Any]:
    """Which code a run used: the git commit, whether the tracked method files differ from it (both
    None where git is missing), and the hash of the package sources and prompt files
    (``source_tree``). Every receipt records it, so that it says what produced it (identity only
    warns)."""
    status = git_output(root, "status", "--porcelain", "--", *CODE_PATHS)
    return {
        "git_head": git_output(root, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        **source_tree(root),
    }


def runtime_identity() -> dict[str, Any]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
    }


def device_name(device: str) -> str:
    """What a device is, for a record of the machine's speed: the model name ``nvidia-smi`` gives
    the GPU a ``cuda`` device is (``cuda:1`` is the second), so no CUDA context is created in the
    calling process; ``cpu`` stays ``cpu``. A GPU that cannot be asked (no ``nvidia-smi``, a
    non-zero exit, a timeout) keeps the name it was given and is warned about once, so that a
    record of the given name can be told from a GPU that was named; a device that is not ``cuda``
    or ``cuda:<index>`` is a ``ValueError``."""
    if not device.startswith("cuda"):
        return device
    kind, _, suffix = device.partition(":")
    if kind != "cuda" or (suffix and not suffix.isdigit()):
        raise ValueError(f"A cuda device is 'cuda' or 'cuda:<index>', got {device!r}")
    index = int(suffix or 0)
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        warn(
            "device",
            f"nvidia-smi could not name the GPU of device {device!r} ({error!r}); the record "
            f"keeps {device!r}",
            device=device,
        )
        return device
    names = done.stdout.strip().splitlines()
    return names[index].strip() if index < len(names) else device


def java_executable() -> str | None:
    """Java for the PTB tokenizer and SPICE: PATH first, then this environment's bin directory."""
    found = shutil.which("java")
    if found:
        return found
    candidate = Path(sys.executable).parent / "java"
    return str(candidate) if candidate.is_file() else None


def ensure_java_on_path() -> str:
    java = java_executable()
    if java is None:
        raise FileNotFoundError(
            "Java is required for the Stanford PTB tokenizer and SPICE; "
            "install OpenJDK 8 (environment/conda-explicit-linux64-py314.txt lists it) "
            "or put a JRE 8 on PATH"
        )
    directory = str(Path(java).parent)
    if directory not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
    return java


def ptb_tokenizer_jar() -> Path:
    """The Stanford CoreNLP 3.4.1 jar that pycocoevalcap's PTB tokenizer runs."""
    spec = find_spec("pycocoevalcap.tokenizer.ptbtokenizer")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("pycocoevalcap is required for the Stanford PTB tokenizer")
    jar = Path(spec.origin).with_name("stanford-corenlp-3.4.1.jar")
    if not jar.is_file():
        raise FileNotFoundError(f"The pycocoevalcap Stanford PTB jar is missing at {jar}")
    return jar
