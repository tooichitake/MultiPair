"""Every name a stage notebook source takes from the package exists, so a renamed table function
or layout constant fails here and not in the slow notebook run."""

from __future__ import annotations

import ast
import importlib
from types import ModuleType

import pytest

from fakes.paths import REPOSITORY

SOURCES = sorted((REPOSITORY / "notebooks" / "src").glob("*.py"))


def imported_names(tree: ast.AST) -> dict[str, tuple[str, str]]:
    """Local name -> (module, imported name) of every ``from caption_curation... import``."""
    return {
        (alias.asname or alias.name): (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("caption_curation")
        for alias in node.names
    }


def resolve(module: str, name: str) -> object:
    try:
        return importlib.import_module(f"{module}.{name}")
    except ModuleNotFoundError:
        return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.stem)
def test_the_package_names_a_notebook_reads_exist(source):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    modules = {}
    for local, (module, name) in imported_names(tree).items():
        target = resolve(module, name)  # the import itself must work
        if isinstance(target, ModuleType):
            modules[local] = target
    attributes = [
        (node.value.id, node.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in modules
    ]
    assert attributes, "the notebook uses none of its imported modules"
    missing = [f"{name}.{attr}" for name, attr in attributes if not hasattr(modules[name], attr)]
    assert not missing
