"""Number formats and the method styles of the figures."""

from __future__ import annotations

import numpy as np
import pytest

from caption_curation.viz.style import display_number, method_color, method_label, method_style


def test_display_number_formats_counts_and_fractions():
    assert display_number(542401) == "542,401"
    assert display_number(542400.9999999988) == "542,401"
    assert display_number(0.363) == "0.363"
    assert display_number(None) == "-" and display_number(float("nan")) == "-"
    assert display_number(np.int64(3)) == "3" and display_number(True) == "True"


def test_method_styles_are_stable():
    assert method_label("sync") == "SynC"
    assert method_color("unknown_arm") == method_style("unknown_arm").color
    assert method_label("unknown_arm") == "unknown arm"


def test_every_method_has_its_own_colour_and_stays_distinguishable():
    from caption_curation.registry import METHOD_NAMES
    from caption_curation.viz.style import METHOD_STYLES

    colors = [method_color(name) for name in METHOD_NAMES]
    assert len(set(colors)) == len(colors) == len(METHOD_STYLES)

    def lab(hex_color):
        rgb = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return rgb

    # Deuteranopia (Machado 2009, severity 1): no two methods collapse to one colour.
    matrix = np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    )
    simulated = [np.clip(matrix @ lab(c), 0, 1) for c in colors]
    distances = [np.linalg.norm(a - b) for i, a in enumerate(simulated) for b in simulated[i + 1 :]]
    assert min(distances) > 0.03


def test_figure_pdf_is_vector_with_embedded_fonts_and_the_same_bytes_twice(tmp_path):
    from caption_curation.viz.style import figure_pdf, new_figure, plot_style
    from fakes.figures import assert_paper_pdf

    def draw() -> bytes:
        with plot_style():
            figure = new_figure(3.5, 2.0)
            axis = figure.subplots()
            axis.plot([0, 1, 2], [0, 1, 4], label="CIDEr")
            axis.set_xlabel("Windows")
            axis.legend()
            return figure_pdf(figure)

    first = draw()
    path = tmp_path / "figure.pdf"
    path.write_bytes(first)
    assert_paper_pdf(path)
    assert first == draw()


PAPER_TEXT = "Images per caption (%), CIDEr + − – × ± ≥ ≤ Δ σ ρ μ · (a) (b) 0123456789 abcXYZ"  # noqa: RUF001
PAPER_MATH = r"$k$ and $w^{*}$ and $\Delta \geq 0$"


def _draw_paper_text_figure(math: str = PAPER_MATH) -> bytes:
    from caption_curation.viz.style import figure_pdf, new_figure, panel_letters, plot_style

    with plot_style():
        figure = new_figure(3.5, 2.0)
        axes = figure.subplots(1, 2)
        for axis in axes:
            axis.plot([-1, 0, 1], [-2, 0, 2], label=PAPER_TEXT)
            axis.set_xlabel(PAPER_TEXT)
            axis.set_title(math)
            axis.legend()
        panel_letters(axes)
        return figure_pdf(figure)


def test_style_sets_the_text_in_times_at_one_size():
    from matplotlib import font_manager

    from caption_curation.viz.fonts import FAMILY
    from caption_curation.viz.style import RC_PARAMS, TEXT_SIZE, plot_style

    with plot_style():
        for weight, style in (("normal", "normal"), ("bold", "normal"), ("normal", "italic")):
            found = font_manager.findfont(
                font_manager.FontProperties(family=FAMILY, weight=weight, style=style),
                fallback_to_default=False,
            )
            assert "texgyretermes" in found
    sizes = {value for key, value in RC_PARAMS.items() if key.endswith(("size", "fontsize"))}
    assert RC_PARAMS["font.family"] == FAMILY and TEXT_SIZE == 8
    assert sizes >= {TEXT_SIZE} and all(  # every text size is the one constant
        RC_PARAMS[key] == TEXT_SIZE
        for key in RC_PARAMS
        if key.endswith("labelsize") or key in ("font.size", "legend.fontsize", "axes.titlesize")
    )


def test_every_character_of_the_paper_figures_is_in_the_font_and_the_pdf_embeds_only_termes(
    caplog, recwarn
):
    import logging
    import re

    with caplog.at_level(logging.WARNING, logger="matplotlib"):
        data = _draw_paper_text_figure()
    messages = [record.getMessage() for record in caplog.records]
    messages += [str(warning.message) for warning in recwarn.list]
    assert not [m for m in messages if "missing" in m.lower() or "findfont" in m.lower()]
    base_fonts = re.findall(rb"/BaseFont /(\S+)", data)
    assert base_fonts and all(b"TeXGyreTermes" in name for name in base_fonts), base_fonts
    assert b"DejaVu" not in data and b"/Type3" not in data and b"/FontFile2" in data


def test_a_missing_font_file_is_an_error_that_names_the_file_and_the_package(monkeypatch, tmp_path):
    from caption_curation.viz import fonts

    fonts.register_fonts.cache_clear()
    monkeypatch.setattr(fonts, "FONT_DIR", tmp_path)
    try:
        with pytest.raises(
            FileNotFoundError, match=r"texgyretermes-regular\.otf.*package `tex-gyre`"
        ):
            fonts.register_fonts()
    finally:
        fonts.register_fonts.cache_clear()


def test_a_math_symbol_the_font_lacks_comes_from_the_math_fallback_without_a_warning(recwarn):
    """Termes has no ``\\star``: matplotlib takes that one symbol from STIX (no paper figure
    uses it); the text around it stays Termes."""
    data = _draw_paper_text_figure(r"$w^{\star}$")
    assert not [w for w in recwarn.list if "missing" in str(w.message).lower()]
    assert b"TeXGyreTermes" in data
