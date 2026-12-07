"""Repository paths for tests (the checkout under test and its tests directory) and the digest of
a directory."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

TESTS = Path(__file__).resolve().parents[1]
REPOSITORY = TESTS.parent
CONFIGS = REPOSITORY / "configs"
# The dataset catalog and the machine overlay sit beside the profiles but are not profiles.
PROFILES = sorted(
    path for path in CONFIGS.glob("*.toml") if path.name not in ("datasets.toml", "machine.toml")
)


def load_tool(name: str) -> ModuleType:
    """The script ``tools/<name>.py`` loaded as a module (``tools`` is not a package)."""
    spec = importlib.util.spec_from_file_location(name, REPOSITORY / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digests(directory: Path) -> dict[str, str]:
    """Relative path -> SHA-256 of every file below ``directory`` (empty when it is missing)."""
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def files_under(root: Path) -> list[Path]:
    return sorted(root.rglob("*"))


def commit_all(root: Path, *paths: str) -> None:
    """Make ``root`` a git repository whose first commit holds ``paths`` (everything by default):
    the protocol record names the commit it was written from."""
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@test"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "--", *(paths or (".",))], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "tracked"], check=True)
