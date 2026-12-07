"""The receipt says which code produced a run."""

from __future__ import annotations

import subprocess
from pathlib import Path

from caption_curation.utils.env import source_identity, tracked_changes, untracked


def test_source_identity_hashes_the_package_and_reads_git(tmp_path: Path) -> None:
    package = tmp_path / "src" / "caption_curation"
    package.mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    (package / "prompt.txt").write_text("check\n")
    plain = source_identity(tmp_path)
    assert plain["git_head"] is None and plain["git_dirty"] is None and plain["source_files"] == 2

    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "m"], check=True)
    clean = source_identity(tmp_path)
    assert len(clean["git_head"]) == 40 and clean["git_dirty"] is False
    assert clean["source_tree_sha256"] == plain["source_tree_sha256"]

    (package / "a.py").write_text("x = 2\n")
    dirty = source_identity(tmp_path)
    assert dirty["git_dirty"] is True and dirty["source_tree_sha256"] != clean["source_tree_sha256"]


def test_the_work_tree_check_covers_notebooks_and_tools(tmp_path: Path) -> None:
    (tmp_path / "src" / "caption_curation").mkdir(parents=True)
    for folder in ("notebooks", "tools"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "x.txt").write_text("1\n")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "m"], check=True)
    assert source_identity(tmp_path)["git_dirty"] is False
    for folder in ("notebooks", "tools"):
        (tmp_path / folder / "x.txt").write_text("2\n")
        assert source_identity(tmp_path)["git_dirty"] is True, folder
        (tmp_path / folder / "x.txt").write_text("1\n")


def test_tracked_changes_lists_modified_tracked_files_and_ignores_untracked_ones(
    tmp_path: Path,
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.toml").write_text("a = 1\n")
    assert tracked_changes(tmp_path) is None  # not a repository: git cannot be asked
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "m"], check=True)
    assert tracked_changes(tmp_path) == []
    (tmp_path / "configs" / "b.toml").write_text("b = 1\n")  # untracked
    assert tracked_changes(tmp_path) == [] and source_identity(tmp_path)["git_dirty"] is True
    (tmp_path / "configs" / "a.toml").write_text("a = 2\n")
    assert tracked_changes(tmp_path) == [" M configs/a.toml"]
    (tmp_path / "elsewhere.txt").write_text("x\n")  # outside the code paths and untracked
    assert tracked_changes(tmp_path) == [" M configs/a.toml"]


def test_the_toolchain_environment_puts_the_conda_compilers_first(tmp_path: Path) -> None:
    from caption_curation.utils.env import toolchain_environment

    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "x86_64-conda-linux-gnu-cc").write_text("")
    variables = toolchain_environment(tmp_path)
    assert variables["PATH"].startswith(str(tmp_path / "bin"))
    assert "CXX" not in variables  # only compilers that exist
    import os

    if not os.environ.get("CC"):
        assert variables["CC"] == str(tmp_path / "bin" / "x86_64-conda-linux-gnu-cc")


def test_an_absolute_path_under_an_earlier_root_resolves_under_the_current_root(tmp_path) -> None:
    from caption_curation.utils.env import resolve

    root = tmp_path / "caption-curation"
    (root / "runs" / "a").mkdir(parents=True)
    (root / "runs" / "a" / "b.json").write_text("{}")
    old = "/srv/someone/research/Old Project Name/runs/a/b.json"
    assert resolve(root, old) == root / "runs" / "a" / "b.json"
    assert resolve(root, "/nowhere/else.json") == Path("/nowhere/else.json")  # left as written
    assert resolve(root, "runs/a/b.json") == root / "runs" / "a" / "b.json"


def test_untracked_names_the_files_git_does_not_know(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.toml").write_text("a = 1\n")
    assert untracked(tmp_path, [tmp_path / "configs" / "a.toml"]) is None  # no repository
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "m"], check=True)
    (tmp_path / "configs" / "b.toml").write_text("b = 1\n")
    paths = [tmp_path / "configs" / "a.toml", tmp_path / "configs" / "b.toml"]
    assert untracked(tmp_path, paths) == ["configs/b.toml"]
    assert untracked(tmp_path, paths[:1]) == []
    assert untracked(tmp_path, [tmp_path / "configs" / "missing.toml"]) == ["configs/missing.toml"]
    assert untracked(tmp_path, [Path("/elsewhere/c.toml")]) == ["/elsewhere/c.toml"]
