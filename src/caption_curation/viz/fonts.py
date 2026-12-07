"""The plot font: Times (TeX Gyre Termes), the body font of the IEEE Transactions template,
registered with matplotlib from the TeX Live installation (``tex-gyre`` package). The folder is
``CAPTION_CURATION_FONT_DIR`` when set, else the folder in which ``kpsewhich`` finds the regular
face, else the system folder of the Debian/Ubuntu package ``fonts-texgyre``."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

FONT_DIR: Path | None = None  # set to override the lookup of ``font_dir``
FONT_FILES = (
    "texgyretermes-regular.otf",
    "texgyretermes-italic.otf",
    "texgyretermes-bold.otf",
    "texgyretermes-bolditalic.otf",
)
FAMILY = "TeX Gyre Termes"  # the family name the four files register under
SYSTEM_DIRS = (  # the Debian/Ubuntu package fonts-texgyre
    Path("/usr/share/texmf/fonts/opentype/public/tex-gyre"),
    Path("/usr/share/fonts/opentype/texgyre"),
)


def font_dir() -> Path:
    """The folder of the four faces: ``FONT_DIR``, ``CAPTION_CURATION_FONT_DIR`` or kpsewhich."""
    if FONT_DIR is not None:
        return FONT_DIR
    if folder := os.environ.get("CAPTION_CURATION_FONT_DIR"):
        return Path(folder)
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is not None:
        found = subprocess.run(
            [kpsewhich, FONT_FILES[0]], capture_output=True, text=True, check=False
        ).stdout.strip()
        if found:
            return Path(found).parent
    for system in SYSTEM_DIRS:
        if (system / FONT_FILES[0]).is_file():
            return system
    raise FileNotFoundError(
        f"plot font {FONT_FILES[0]} not found: install the TeX Live package `tex-gyre` or set "
        "CAPTION_CURATION_FONT_DIR to the folder that holds it"
    )


@cache
def register_fonts() -> None:
    """Register the four Termes faces (regular, italic, bold, bold italic) with matplotlib,
    once per process. A missing file is an error: a figure never falls back to another font."""
    from matplotlib import font_manager

    folder = font_dir()
    paths = [folder / name for name in FONT_FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"plot font {path} is missing: install the TeX Live package `tex-gyre` "
                f"(files {', '.join(FONT_FILES)} in {folder})"
            )
    for path in paths:
        font_manager.fontManager.addfont(str(path))
