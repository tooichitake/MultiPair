"""Reading a profile: TOML with ``extends``, merged tables, typed construction of the
section dataclasses (unknown keys are an error) and the dataset catalog."""

from __future__ import annotations

import dataclasses
import tomllib
import types
import typing
from pathlib import Path
from typing import Any

from .run import Config, to_dict


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def read_toml(path: Path, _chain: tuple[Path, ...] = ()) -> dict:
    """A TOML file with its ``extends`` chain resolved (paths relative to the including file)."""
    path = path.resolve()
    if path in _chain:
        raise ValueError(f"extends cycle: {' -> '.join(str(p) for p in (*_chain, path))}")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _merge(read_toml(path.parent / parent, (*_chain, path)), data)


def profile_files(path: Path | str) -> list[Path]:
    """The files a profile is read from: the profile and the files of its ``extends`` chain, child
    first (``configs/machine.toml`` and the dataset catalog are not part of the chain)."""
    files: list[Path] = []
    path = Path(path).resolve()
    while path not in files:  # a cycle ends the walk; ``read_toml`` reports it
        files.append(path)
        with path.open("rb") as stream:
            parent = tomllib.load(stream).get("extends")
        if parent is None:
            break
        path = (path.parent / parent).resolve()
    return files


def _coerce(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if hint is Any or hint is dict:
        return value
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(hint)
        if value is None and type(None) in options:
            return None
        errors = []
        for option in options:
            if option is type(None):
                continue
            try:
                return _coerce(value, option, where)
            except (TypeError, ValueError) as error:
                errors.append(str(error))
        raise TypeError(f"{where}: {value!r} matches none of {hint} ({'; '.join(errors)})")
    if origin is typing.Literal:
        if value not in typing.get_args(hint):
            raise ValueError(f"{where}: {value!r} is not one of {typing.get_args(hint)}")
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{where}: expected a list, got {value!r}")
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(item, args[0], where) for item in value)
        if len(args) != len(value):
            raise TypeError(f"{where}: expected {len(args)} items, got {value!r}")
        return tuple(_coerce(item, arg, where) for item, arg in zip(value, args, strict=True))
    if origin is dict:
        key_hint, value_hint = typing.get_args(hint)
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a table, got {value!r}")
        return {
            _coerce(key, key_hint, where): _coerce(item, value_hint, f"{where}.{key}")
            for key, item in value.items()
        }
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{where}: expected an integer, got {value!r}")
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{where}: expected true/false, got {value!r}")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise TypeError(f"{where}: expected a string, got {value!r}")
        return value
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    raise TypeError(f"{where}: unsupported configuration type {hint}")


def _build(cls: type, values: dict, where: str) -> Any:
    if not isinstance(values, dict):
        raise TypeError(f"[{where}] must be a table")
    hints = typing.get_type_hints(cls)
    names = {item.name for item in dataclasses.fields(cls) if item.name != "path"}
    unknown = set(values) - names
    if unknown:
        raise KeyError(f"[{where}] has unknown keys {sorted(unknown)}; allowed: {sorted(names)}")
    arguments = {
        name: _coerce(value, hints[name], f"{where}.{name}") for name, value in values.items()
    }
    return cls(**arguments)


MACHINE_FILE = "machine.toml"
# The dataset catalog of a project: which prepared input serves each role of each source.
CATALOG = "configs/datasets.toml"


def load_config(path: Path | str) -> Config:
    """Read a source profile and resolve ``extends``.

    ``machine.toml`` beside the profile (git-ignored) holds machine-specific settings such as the
    memory cgroup and is merged after the profile.
    """
    path = Path(path).resolve()
    raw = read_toml(path)
    machine = path.parent / MACHINE_FILE
    if machine.is_file() and path.name != MACHINE_FILE:
        raw = _merge(raw, read_toml(machine))
    # Partial tables inherit the dataclass defaults of their own section (e.g. the SD1.4 recipe of
    # [sd_pool]), not the defaults of the field type.
    config = _build(Config, _merge(to_dict(Config()), raw), "config")
    return dataclasses.replace(config, path=str(path))


def load_catalog(root: Path) -> dict:
    """The dataset catalog (``configs/datasets.toml``): where each prepared source lives."""
    return read_toml(root / CATALOG)
