"""The vocabulary the macro modules are written in: formats, names and the constructors of the
cells a macro reads.

Macro names are ASCII letters only (a LaTeX control sequence has no digits or underscores):
``<quantity><Subject><Control><Profile><Domain>`` in camel case, with the arm and profile parts
below. The arm ids are the registry's; the parts are spelled here and nowhere else.
"""

from __future__ import annotations

from typing import Any

from .numbers import Cell, Format, Macro, Ref, Rows, Use
from .paper_layout import (
    FULL,
    MAIN,
    NO_PRICE,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PCMNET,
    RANDOM,
    REDRAW,
    RELATED_ONE,
    RELATED_TWO,
    SYNC,
)

ARM = {
    PCMNET: "Orig",
    SYNC: "Sync",
    MAIN: "Ours",
    NO_RENDERS: "NoRender",
    ON_POOL: "OnPool",
    NO_PRICE: "NoPrice",
    RANDOM: "RandomSel",
    FULL: "AllRender",
    REDRAW: "Redraw",
    RELATED_ONE: "RelatedOne",
    RELATED_TWO: "RelatedTwo",
    ONE_IMAGE: "OneImage",
}
PROFILE = {"coco": "Coco", "flickr30k": "Flickr", "cc3m": "Ccm", "ss1m": "Ssm"}
DOMAIN = {
    "coco": "Coco",
    "flickr30k": "Flickr",
    "nocaps": "Nocaps",
    "nocaps-in": "NocapsIn",
    "nocaps-near": "NocapsNear",
    "nocaps-out": "NocapsOut",
}

F0 = Format(0, thousands=True)
F1, F2, F3 = Format(1), Format(2), Format(3)
CIDER1, CIDER2 = Format(1, scale=100), Format(2, scale=100)
PCT0, PCT1, PCT3 = Format(0, percent=True), Format(1, percent=True), Format(3, percent=True)
# A value already in percent (a captured share): printed with the percent sign, not scaled.
PP0, PP1 = Format(0, suffix=r"\%"), Format(1, suffix=r"\%")


def cell(table: str, column: str, /, **where: Any) -> Cell:
    return Cell(table, column, tuple(where.items()))


def rows(table: str, column: str | None = None, /, **where: Any) -> Rows:
    return Rows(table, tuple(where.items()), column)


def score(profile: str, arm: str, domain: str, metric: str = "CIDEr", captioner="pcmnet") -> Cell:
    """The mean over the seeds of a metric of an arm at the chosen windows (native scale)."""
    return cell(
        "results_long",
        "value",
        profile=profile,
        captioner=captioner,
        arm=arm,
        domain=domain,
        seed="mean",
        metric=metric,
    )


def record(name: str, fmt: Format, table: str, column: str, /, **where: Any) -> Macro:
    """A number a table passes through from a native record."""
    return Macro(name, "record", (cell(table, column, **where),), fmt)


def derived(name: str, fmt: Format, derivation: str, *refs: Ref) -> Macro:
    """A registered function of cells; the function ``value`` of one cell is the cell itself, so
    the macro is a ``record`` (or ``input``, ``history``) macro of that cell."""
    if derivation == "value" and len(refs) == 1 and isinstance(refs[0], Cell):
        table = refs[0].table
        return Macro(
            name, {"literature": "input", "history": "history"}.get(table, "record"), refs, fmt
        )
    return Macro(name, "derived", refs, fmt, derivation)


def cited(name: str, fmt: Format, /, **where: Any) -> Macro:
    """A published number of another method (literature.csv)."""
    return Macro(name, "input", (cell("literature", "value", **where),), fmt)


def remembered(name: str, fmt: Format, key: str) -> Macro:
    """A number an earlier revision measured (history.csv)."""
    return Macro(name, "history", (cell("history", "value", key=key),), fmt)


def used(name: str) -> Use:
    return Use(name)


def key(profile: str, domain: str) -> str:
    return f"{PROFILE[profile]}{DOMAIN[domain]}"


def cider_macro(profile: str, arm: str, domain: str, fmt: Format = CIDER2) -> Macro:
    """``cider<Arm><Profile><Domain>``: the CIDEr (x100) of an arm trained on ``profile``."""
    return derived(
        f"cider{ARM[arm]}{key(profile, domain)}", fmt, "value", score(profile, arm, domain)
    )


def gain_macro(
    profile: str,
    domain: str,
    subject: str,
    control: str,
    fmt: Format = CIDER2,
    suffix: str = "",
    captioner: str = "pcmnet",
) -> Macro:
    """``gain[Viecap]<Subject><Control><Profile><Domain>``: subject minus control CIDEr (x100); the
    name of a second captioner's gain carries the captioner after ``gain``."""
    prefix = "" if captioner == "pcmnet" else captioner.capitalize()
    name = f"gain{prefix}{ARM[subject]}{ARM[control]}{key(profile, domain)}{suffix}"
    return derived(
        name,
        fmt,
        "difference",
        score(profile, subject, domain, captioner=captioner),
        score(profile, control, domain, captioner=captioner),
    )


def gains(profile: str, domain: str, subject: str, control: str) -> list[Macro]:
    """The difference at two decimals and at one (``...One``), as the text prints both."""
    return [
        gain_macro(profile, domain, subject, control),
        gain_macro(profile, domain, subject, control, CIDER1, "One"),
    ]
