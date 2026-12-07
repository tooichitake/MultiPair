"""Every macro of the report, in the order ``macros.tex`` lists them."""

from __future__ import annotations

from . import (
    macros_content,
    macros_data,
    macros_examples,
    macros_results,
    macros_selection,
    macros_text,
)
from .numbers import Macro

MACROS: tuple[Macro, ...] = (
    *macros_results.MACROS,
    *macros_data.MACROS,
    *macros_selection.MACROS,
    *macros_text.MACROS,
    *macros_content.MACROS,
    *macros_examples.MACROS,
)
