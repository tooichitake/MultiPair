"""The profiles against the configuration dataclasses: a profile lists only what differs from the
value it would get without the line."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from caption_curation.config import Config, load_config, to_dict
from fakes.paths import PROFILES


def as_toml_value(value: object) -> object:
    """The form a TOML file gives a resolved value (a tuple is a list)."""
    return list(value) if isinstance(value, tuple) else value


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.name)
def test_a_profile_sets_no_key_to_the_value_it_would_have_without_the_line(path: Path) -> None:
    """The value a key would get without the line is the dataclass default, or for a profile that
    ``extends`` another one the parent's resolved value."""
    own = tomllib.loads(path.read_text(encoding="utf-8"))
    parent = own.get("extends")
    base = to_dict(Config() if parent is None else load_config(path.parent / parent))
    restated = [
        f"[{table}] {key} = {value!r}"
        for table, values in own.items()
        if isinstance(values, dict)
        for key, value in values.items()
        if as_toml_value(base.get(table, {}).get(key, object())) == value
    ]
    assert not restated, f"{path.name} restates {restated}"
