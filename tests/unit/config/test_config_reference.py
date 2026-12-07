"""The configuration reference: ``configs/README.md`` names every section, and the dataclasses
explain every key.

The reference of a key (meaning, unit, default and the decision behind the default) is the comment
above its field, or its name in the class docstring; a second copy elsewhere only goes stale. These
tests keep the reference complete: a section or a key added without its words fails here, and the
helper that judges a class is tested on classes that must fail.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import io
import re
import textwrap
import tokenize
import typing
from collections.abc import Iterator

import pytest

from caption_curation.config import Config
from fakes.paths import CONFIGS, PROFILES

README = CONFIGS / "README.md"
NESTED_SECTIONS = ("[audit.engine]", "[viecap.model]", "[viecap.retrieval.<benchmark>]")


def nested_dataclasses(annotation: object) -> Iterator[type]:
    """The dataclasses an annotation names (``dict[str, RetrievalEntry]`` names one)."""
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        yield annotation
    for argument in typing.get_args(annotation):
        yield from nested_dataclasses(argument)


def section_classes() -> list[type]:
    """Every dataclass a profile fills below ``Config``: its sections, the classes nested in them
    (the audit engine, the network and retrieval entries of ViECap) and the base classes whose
    fields a section inherits."""
    found: dict[type, None] = {}

    def visit(cls: type) -> None:
        if cls in found:
            return
        found[cls] = None
        for base in cls.__mro__[1:]:
            if dataclasses.is_dataclass(base):
                visit(base)
        for annotation in typing.get_type_hints(cls).values():
            for nested in nested_dataclasses(annotation):
                visit(nested)

    visit(Config)
    del found[Config]
    return list(found)


def explained_fields(cls: type) -> dict[str, bool]:
    """Field name -> whether the class source explains it (see ``explanations``)."""
    return explanations(textwrap.dedent(inspect.getsource(cls)))


def explanations(source: str) -> dict[str, bool]:
    """Field name -> whether the source of a class explains it: a comment on a line of its own
    directly above the field (the trailing comment of the field above explains that field, not
    this one), a comment on the field's own lines, or its name as a whole word in the class
    docstring (a name inside a longer word does not count)."""
    body = ast.parse(source).body[0]
    docstring = ast.get_docstring(body) or ""
    comments, own_line_comments = set(), set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comments.add(token.start[0])
            if token.line.lstrip().startswith("#"):
                own_line_comments.add(token.start[0])
    result = {}
    for node in body.body:
        if not (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)):
            continue
        if ast.unparse(node.annotation).startswith("ClassVar"):
            continue  # a class constant, not a key
        name = node.target.id
        own_lines = range(node.lineno, node.end_lineno + 1)
        result[name] = (
            node.lineno - 1 in own_line_comments
            or any(line in comments for line in own_lines)
            or re.search(rf"\b{re.escape(name)}\b", docstring) is not None
        )
    return result


def test_the_readme_names_every_section_of_the_configuration() -> None:
    readme = README.read_text(encoding="utf-8")
    sections = [field.name for field in dataclasses.fields(Config) if field.name != "path"]
    missing = [name for name in sections if f"`[{name}]`" not in readme]
    assert not missing, f"configs/README.md does not name the sections {missing}"
    missing = [name for name in NESTED_SECTIONS if f"`{name}`" not in readme]
    assert not missing, f"configs/README.md does not name the nested sections {missing}"


def test_the_readme_lists_every_profile() -> None:
    readme = README.read_text(encoding="utf-8")
    missing = [path.name for path in PROFILES if f"`{path.name}`" not in readme]
    assert not missing, f"configs/README.md does not list the profiles {missing}"


@pytest.mark.parametrize("cls", section_classes(), ids=lambda cls: cls.__name__)
def test_every_key_of_a_section_is_explained_in_its_dataclass(cls: type) -> None:
    unexplained = [name for name, explained in explained_fields(cls).items() if not explained]
    assert not unexplained, (
        f"{cls.__module__}.{cls.__name__}: put a comment line directly above "
        f"{unexplained}, or name them in the class docstring"
    )


def test_the_helper_counts_a_comment_above_a_trailing_comment_and_a_word_of_the_docstring() -> None:
    source = textwrap.dedent(
        '''
        class Probe:
            """The ``kept`` setting and a warm-up phase."""

            # a comment on its own line explains the field below it
            above: int = 1
            trailing: int = 2  # a trailing comment explains its own field
            kept: int = 3

            # a comment separated by a blank line from the field below does not explain it

            separated: int = 4
        '''
    )
    assert explanations(source) == {
        "above": True,
        "trailing": True,
        "kept": True,  # its name is a word of the docstring
        "separated": False,
    }


def test_the_helper_refuses_a_field_that_only_borrows_the_comment_of_the_field_above() -> None:
    """Mutation of ``EngineConfig``: the comment of ``kv_cache_dtype`` removed left the trailing
    comment of the field above it on the line above, and the old rule counted it."""
    source = textwrap.dedent(
        '''
        class Probe:
            """Settings."""

            linear_backend: str = "b12x"  # vLLM's NVFP4 linear kernel
            kv_cache_dtype: str = "fp8"
        '''
    )
    assert explanations(source) == {"linear_backend": True, "kv_cache_dtype": False}


def test_the_helper_refuses_a_field_whose_name_is_part_of_a_longer_word_of_the_docstring() -> None:
    """Mutation of ``TrainingConfig``: ``arm: int = 0`` without a comment passed because the
    docstring says "warm-up"."""
    source = textwrap.dedent(
        '''
        class Probe:
            """The steps of the warm-up."""

            arm: int = 0
            steps: int = 1
        '''
    )
    assert explanations(source) == {"arm": False, "steps": True}
