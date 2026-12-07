"""Helpers of the tests of the figures: drop or alter the rows of a tidy table and find the artist
of a drawn figure."""

from __future__ import annotations

from caption_curation.report.outputs import BuildContext


def without(ctx: BuildContext, table: str, **fields) -> BuildContext:
    """``ctx`` without the rows of ``table`` whose fields equal ``fields``."""
    kept = [
        row
        for row in ctx.tables[table]
        if not all(row.get(key) == value for key, value in fields.items())
    ]
    return BuildContext(ctx.records, {**ctx.tables, table: kept})


def altered(ctx: BuildContext, table: str, change) -> BuildContext:
    """``ctx`` with ``change(row)`` applied to a copy of every row of ``table``."""
    rows = [change(dict(row)) for row in ctx.tables[table]]
    return BuildContext(ctx.records, {**ctx.tables, table: rows})


def drawn(axis, gid: str):
    """The artist of the axes with the id ``gid`` (one exactly)."""
    found = [artist for artist in axis.findobj() if artist.get_gid() == gid]
    assert len(found) == 1, (gid, len(found))
    return found[0]


def rows(ctx: BuildContext, table: str, **where) -> list[dict]:
    return [r for r in ctx.tables[table] if all(r.get(k) == v for k, v in where.items())]
