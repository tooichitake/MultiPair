"""Figures in tests: the paper standard of a written figure (vector PDF with embedded TrueType
fonts, one page, at most two-column width), the standard of the diagnostic PNG of a stage (300 dpi)
and a cheap resolution for the stage tests that only look at which files a stage writes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from matplotlib.figure import Figure
from PIL import Image

from caption_curation.viz.style import TWO_COLUMN

SMALL_DPI = 40
PNG = b"\x89PNG\r\n\x1a\n"
POINTS_PER_INCH = 72


def pdf_size(path: Path) -> tuple[float, float]:
    """The width and height in inches of the one page of the PDF at ``path``, read from its
    ``/MediaBox`` (a page tree of one page, every object uncompressed, as matplotlib writes it)."""
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type /Page\b(?!s)", data)) == 1
    (box,) = re.findall(rb"/MediaBox \[\s*([^\]]+)\]", data)
    x0, y0, x1, y1 = (float(number) for number in box.split())
    return (x1 - x0) / POINTS_PER_INCH, (y1 - y0) / POINTS_PER_INCH


def assert_paper_pdf(path: Path) -> Path:
    """A vector figure of the paper: a PDF of one page no wider than two columns whose fonts are
    all TeX Gyre Termes, embedded as TrueType (a ``/FontFile2`` stream each), and that carries no
    date or producer."""
    assert path.suffix == ".pdf" and path.is_file()
    width, _ = pdf_size(path)
    assert width <= TWO_COLUMN + 0.11  # the tight box pads 0.05 in a side
    data = path.read_bytes()
    assert b"/FontFile2" in data and b"/Type3" not in data
    base_fonts = re.findall(rb"/BaseFont /(\S+)", data)
    assert base_fonts and all(b"TeXGyreTermes" in name for name in base_fonts), base_fonts
    assert b"/CreationDate" not in data and b"/Producer" not in data
    return path


def assert_paper_png(path: Path) -> Path:
    assert path.suffix == ".png" and path.is_file()
    with Image.open(path) as image:
        assert image.format == "PNG"
        dpi = image.info["dpi"][0]
        assert round(dpi) == 300
        assert (
            image.width / dpi <= TWO_COLUMN + 0.11  # the tight box pads 0.05 in a side
        )
    return path


def assert_png(path: Path) -> None:
    assert path.read_bytes()[:8] == PNG
    assert_paper_png(path)


def draw_small_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every ``Figure.savefig`` of the test render at ``SMALL_DPI``. The report code saves
    about 25 figures per arm at 300 dpi, most of the time of the stage tests, which only check
    which figure files a stage writes. Tests of the paper standard (``assert_paper_png``) keep the
    real resolution and must not use this."""
    original = Figure.savefig

    def savefig(self: Figure, *args: object, **kwargs: object) -> object:
        return original(self, *args, **{**kwargs, "dpi": SMALL_DPI})

    monkeypatch.setattr(Figure, "savefig", savefig)
