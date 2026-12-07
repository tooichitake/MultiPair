"""The ``files`` keys of a stage's data dictionary as regular expressions (one reader for the unit
tests of the dictionaries and the integration tests that compare a written tree with them)."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from caption_curation.utils.io import load_npz, read_json, read_jsonl

DICTIONARY = "data_dictionary.json"
# Written by the run context beside the stage's own files; no dictionary lists them.
BOOKKEEPING = {"receipt.json", "config.json", "events.jsonl", "invocations.jsonl"}
BOOKKEEPING |= {"warnings.jsonl"}
ENGINE_FILES = ("../judge/engine/",)  # the session files only a real engine writes
# extended_metrics is off in the tiny profile
EXTENDED_FILES = ("seed_<seed>/<domain>/extended", "report/extended_")


DATA_SUFFIXES = {".json", ".jsonl", ".npz", ".csv"}  # the files whose fields a section lists


def file_pattern(key: str) -> re.Pattern:
    """The regular expression of a ``files`` key: ``<name>`` stands for one path component (or a
    part of one), a trailing ``/`` for everything beneath."""
    body = "[^/]+".join(re.escape(part) for part in re.split(r"<[^>]+>", key))
    return re.compile(body + (".*" if key.endswith("/") else "") + "$")


def tree(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }


def check_files(
    directory: Path,
    dictionary: Mapping,
    *,
    ignore: Iterable[str] = (),
    unverified: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Every listed pattern matches a written file and every written file is listed; returns, by
    pattern, the written files it matches. A key starting with ``../`` names a sibling directory
    (its files are compared as ``../<sibling>/...``). ``ignore`` names bookkeeping files of the
    run context; ``unverified`` the path prefixes only a real engine or model writes."""
    names = tree(directory) - set(ignore) - {DICTIONARY}
    for sibling in {key.split("/")[1] for key in dictionary["files"] if key.startswith("../")}:
        names |= {f"../{sibling}/{name}" for name in tree(directory.parent / sibling)}
    unverified = tuple(unverified)
    names = {name for name in names if not name.startswith(unverified)}
    matches = {}
    for key in dictionary["files"]:
        regex = file_pattern(key)
        matches[key] = sorted(name for name in names if regex.match(name))
        if not key.startswith(unverified):
            assert matches[key], f"{key} is listed but no file matches it"
    unlisted = names - {name for found in matches.values() for name in found}
    assert not unlisted, f"written but not listed: {sorted(unlisted)}"
    return matches


def name_pattern(name: str) -> re.Pattern:
    return re.compile(
        "".join(
            ".+" if part.startswith("<") else re.escape(part)
            for part in re.split(r"(<[^>]+>)", name)
        )
    )


def described(section: Mapping) -> list[str]:
    """The field names of a section (a key holds several names, ``a, b, c``)."""
    return [name.strip() for key in section for name in key.split(", ")]


def check_fields(fields: Iterable[str], section: Mapping, label: str, *, exhaustive=False) -> None:
    """Every field has an entry in the section (and, if ``exhaustive``, every entry without a
    placeholder is a written field)."""
    fields = set(fields)
    names = described(section)
    patterns = [name_pattern(name) for name in names]
    undescribed = sorted(f for f in fields if not any(p.fullmatch(f) for p in patterns))
    assert not undescribed, f"{label}: fields without an entry: {undescribed}"
    if exhaustive:
        absent = sorted(n for n in names if "<" not in n and n not in fields)
        assert not absent, f"{label}: entries without a field: {absent}"


def fields_of(path: Path) -> set[str]:
    """The fields of a JSON object, the keys of any line of a JSONL file, the columns of an NPZ
    or the header of a CSV."""
    if path.suffix == ".json":
        return set(read_json(path))
    if path.suffix == ".jsonl":
        return {key for row in read_jsonl(path) for key in row}
    if path.suffix == ".npz":
        return set(load_npz(path))
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            return set(next(csv.reader(stream)))
    raise ValueError(path)


def check_sections(
    directory: Path, dictionary: Mapping, matches: Mapping[str, list[str]], *, exhaustive=()
) -> int:
    """Every written JSON, JSONL, NPZ and CSV file that has a section under its pattern is covered
    by it; returns the number of files checked."""
    checked = 0
    for key, section in dictionary.items():
        if key in ("scope", "files") or key not in matches or not isinstance(section, Mapping):
            continue
        for name in matches[key]:
            path = (directory / name).resolve()
            if path.suffix not in DATA_SUFFIXES:  # a table or figure: its section names the columns
                continue  # it reads (tests/unit/report pins them to what the builders read)
            check_fields(fields_of(path), section, name, exhaustive=key in exhaustive)
            checked += 1
    return checked


def check_written_tree(directory: Path, *, unverified: Iterable[str] = ()) -> dict:
    """The tree a run wrote below ``directory`` against its data dictionary: files (the run
    context's bookkeeping, ``logs/`` and ``notebooks/`` apart) and the fields of the described
    JSON, JSONL, NPZ and CSV files; returns the dictionary."""
    dictionary = read_json(directory / DICTIONARY)
    skipped = (*unverified, "logs/", "notebooks/")
    ignore = BOOKKEEPING - set(dictionary["files"])  # a listed file is compared like any
    matches = check_files(directory, dictionary, ignore=ignore, unverified=skipped)
    check_sections(directory, dictionary, matches)
    return dictionary
