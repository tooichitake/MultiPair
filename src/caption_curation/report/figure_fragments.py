"""The LaTeX fragments of the example figures: the minipage layouts of the paper, written from
the rows of ``examples.csv``. Pure functions of strings; the pictures are made by
``figures_pictures``. The ``\\includegraphics`` paths are ``figures/<name>``."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .examples_rules import FAILURE
from .latex import escape
from .pictures import file_suffix

# An unsupported word, red and underlined for print. The underline is a rule drawn at a fixed
# depth under the word (the line of ``\\underline`` follows the word's own descenders, so it runs
# into the next line of a narrow column); neither ``ulem`` nor ``soul`` is needed. The macro is
# defined at the head of the fragment that uses it.
UNSUPPORTED = (
    r"\providecommand{\unsupported}[1]{\setbox0\hbox{\textcolor{red!70!black}{#1}}\copy0"
    r"\llap{\textcolor{red!70!black}{\vrule width\wd0 height-0.7pt depth 1.1pt}}}"
)
RED = r"\unsupported{%s}"
PER_ROW = 4  # examples side by side
ROW_BREAK = "\n\n\\vspace{6pt}\n"
# The space a tokenised caption (Flickr30k, SS1M) puts before a punctuation mark.
SPACED_PUNCTUATION = re.compile(r" +([.,;:!?])")


def caption_tex(text: str, spans: Sequence[tuple[int, int]] = ()) -> str:
    """A caption as a sentence: the first letter capitalised, no space before a punctuation mark,
    a full stop at the end, LaTeX special characters escaped and the words at ``spans``
    (character offsets into ``text``) in red."""
    body = text.strip()
    shift = len(text) - len(text.lstrip())
    if body and len(body[0].upper()) == 1:
        body = body[0].upper() + body[1:]
    pieces, at = [], 0
    for start, end in sorted((start - shift, end - shift) for start, end in spans):
        pieces += [escape(body[at:start]), RED % escape(body[start:end])]
        at = end
    pieces.append(escape(body[at:]))
    sentence = SPACED_PUNCTUATION.sub(r"\1", "".join(pieces))
    return sentence + ("" if sentence.endswith(".") else ".")


def _rows(cells: Sequence[str]) -> str:
    """The cells in rows of ``PER_ROW``: ``\\hfill`` inside a row, a gap between rows."""
    lines = ["\\hfill\n".join(cells[i : i + PER_ROW]) for i in range(0, len(cells), PER_ROW)]
    return ROW_BREAK.join(lines) + "\n"


def panel_label(number: int, outcome: str | None) -> str:
    """The label of a panel of a figure of named examples: its letter, and the words
    ``Failure case`` for an example that is one."""
    letter = f"({chr(ord('a') + number)})"
    return rf"\textbf{{{letter}{' Failure case' if outcome == FAILURE else ''}}}"


def captions_fragment(
    examples: Sequence[dict], titles: Sequence[str], stem: str, *, lettered: bool = False
) -> str:
    """Test images (``stem``0.jpg, ...) with the reference (``GT``) and the caption of every arm
    (``titles`` name the arms in the order of ``captions``). Each example is a dict with
    ``reference``, ``captions`` (a list of ``(text, spans)``) and ``outcome``; a ``lettered``
    figure prints a bold panel letter on a line of its own above the texts (and ``Failure case``
    after the letter of a failure)."""
    cells = []
    for number, example in enumerate(examples):
        lines = [panel_label(number, example["outcome"])] if lettered else []
        lines.append(rf"\textbf{{GT:}} {caption_tex(example['reference'])}")
        for title, (text, spans) in zip(titles, example["captions"], strict=True):
            lines.append(rf"\textbf{{{title}:}} {caption_tex(text, spans)}")
        cells.append(
            "\\begin{minipage}[t]{0.232\\textwidth}\n"
            f"\\includegraphics[width=\\linewidth]{{figures/{stem}{number}.jpg}}\\\\[2pt]\n"
            "\\raggedright\\footnotesize\n" + "\\\\\n".join(lines) + "\n\\end{minipage}"
        )
    return UNSUPPORTED + "%\n" + _rows(cells)  # "%": no space before the first row


def rerendered_fragment(examples: Sequence[dict], stem: str) -> str:
    """Captions with their pool picture and their render side by side and the SigLIP2 cosine of
    each, the caption in italics (as the training captions of the pairs figure). Each example is
    a dict with ``text``, ``sd`` and ``render`` (the cosines) and ``labels`` (the kinds of the two
    pictures, which are also the suffixes of their files ``stem<example>_<kind>.jpg``)."""
    cells = []
    for number, example in enumerate(examples):
        names = example["labels"]
        files = [f"{stem}{number}_{file_suffix(name)}" for name in names]
        cells.append(
            "\\begin{minipage}[t]{0.232\\textwidth}\\centering\n"
            f"\\includegraphics[width=0.48\\linewidth]{{figures/{files[0]}.jpg}}\\hfill"
            f"\\includegraphics[width=0.48\\linewidth]{{figures/{files[1]}.jpg}}\\\\[1pt]\n"
            f"{{\\footnotesize {names[0]} {example['sd']:.3f}\\hfill "
            f"{names[1]} {example['render']:.3f}}}\\\\[2pt]\n"
            f"\\raggedright\\footnotesize\\textit{{{caption_tex(example['text'])}}}\n\\end{{minipage}}"
        )
    return _rows(cells)


OWN_FRAME = ("ourgreen!80!black", "1pt")  # colour and rule of the frame of an own picture
RELATED_FRAME = ("black!30", "0.4pt")  # and of a picture of another caption
RELATION_FRAMES = {"own": OWN_FRAME, "related": RELATED_FRAME}
# The pairs figure is a grid of four picture slots that fills the 3.49 in column (4 x 0.83 in and
# three gaps of 0.05 in). An example of at most two pictures takes half a row (two slots and a
# gap), next to the following example of at most two pictures; an example of three or four takes
# a row; one of five takes a row of five narrower slots. The widths are in inches, not fractions
# of \columnwidth, because a minipage resets \columnwidth for the minipages inside it.
GRID_SLOTS = 4  # picture slots of a row of the pairs figure
PAIR_SLOTS = {GRID_SLOTS: ("0.83in", "0.05in"), 5: ("0.66in", "0.045in")}  # slots: width, gap
HALF_ROW = "1.71in"  # two slots and a gap
HALF_ROW_PICTURES = 2  # the most pictures of an example that takes half a row
# under a caption (whose last line ends in a strut, so that the captions of two half rows have
# one depth whatever their descenders); between rows
CAPTION_GAP, PAIR_ROW_GAP = "1.3pt", "16pt"


def _framed(file: str, relation: str, label: str, width: str) -> str:
    """One picture of the pairs figure: its file in a frame of the relation's colour and rule that
    keeps the picture's ``width``, and the label of its generator centred under it."""
    colour, rule = RELATION_FRAMES[relation]
    return (
        f"\\begin{{minipage}}[t]{{{width}}}\\centering"
        f"{{\\setlength{{\\fboxsep}}{{0pt}}\\setlength{{\\fboxrule}}{{{rule}}}"
        f"\\fcolorbox{{{colour}}}{{white}}"
        f"{{\\includegraphics[width=\\dimexpr{width}-2\\fboxrule\\relax]{{{file}}}}}}}"
        f"\\\\[1pt]{label}\\end{{minipage}}"
    )


def _pair_block(example: dict, number: int, stem: str) -> str:
    """One example of the pairs figure: the caption in italics, then its pictures left-aligned
    under it. A half-row block is bottom-aligned, so that the pictures of two half rows line up
    whatever the number of lines of their captions."""
    pictures = example["pictures"]
    slots = max(GRID_SLOTS, len(pictures))
    if slots not in PAIR_SLOTS:
        raise ValueError(f"a caption with {len(pictures)} pictures does not fit in one column")
    width, gap = PAIR_SLOTS[slots]
    row = f"\\hspace{{{gap}}}%\n".join(
        _framed(f"figures/{stem}{number}_{j}.jpg", relation, kind, width)
        for j, (relation, kind) in enumerate(pictures)
    )
    box = f"[b]{{{HALF_ROW}}}" if len(pictures) <= HALF_ROW_PICTURES else "[t]{\\columnwidth}"
    return (
        f"\\begin{{minipage}}{box}\\raggedright\\textit{{{caption_tex(example['text'])}}}\\strut"
        f"\\\\[{CAPTION_GAP}]\n{row}\\end{{minipage}}"
    )


def pairs_fragment(examples: Sequence[dict], stem: str) -> str:
    """Captions with every picture of the arm's pairs for them, one column wide, on a grid of four
    picture slots. Each example is a dict with ``text`` and ``pictures``, a list of
    ``(relation, kind)`` (``own`` or ``related``; ``SD`` or ``FLUX``) in the order of the files
    ``stem<example>_<j>.jpg``: the caption in italics, then its pictures left-aligned under it with
    the generator under each. Two consecutive examples of at most two pictures share a row; the
    order of the examples is kept. The fragment sets no font size."""
    rows: list[list[str]] = []
    half_open = False  # the last row holds one half-row block and has room for another
    for number, example in enumerate(examples):
        block = _pair_block(example, number, stem)
        half = len(example["pictures"]) <= HALF_ROW_PICTURES
        if half and half_open:
            rows[-1].append(block)
            half_open = False
        else:
            rows.append([block])
            half_open = half
    joined = [f"\\hspace{{{PAIR_SLOTS[GRID_SLOTS][1]}}}%\n".join(row) for row in rows]
    return f"\n\n\\vspace{{{PAIR_ROW_GAP}}}\n".join("\\noindent" + row for row in joined) + "\n"


# The training pairs of the supplement: one row of the full text width (7.16 in) per caption
# source, its name at the left and two captions side by side, each with its pictures under it on
# slots of 0.48 in (six slots and five gaps fill a block). The captions of a row are bottom-
# aligned (their last lines end in a strut), so that the pictures of a row line up.
SOURCE_LABEL, SOURCE_LABEL_GAP = "0.62in", "0.08in"  # the column of the source names
SOURCE_BLOCK, SOURCE_BLOCK_GAP = "3.13in", "0.15in"  # a caption with its pictures; between two
SOURCE_SLOT, SOURCE_SLOT_GAP, SOURCE_SLOTS = "0.48in", "0.05in", 6
SOURCE_BLOCKS = 2  # captions side by side
SOURCE_ROW_GAP = "6pt"  # between rows


def sources_fragment(examples: Sequence[dict], stem: str) -> str:
    """Captions of each caption source with every picture of the arm's pairs for them, the full
    text width. Each example is a dict with ``source`` (the source's name as the figure prints
    it), ``text`` and ``pictures``, a list of ``(relation, kind)`` in the order of the files
    ``stem<example>_<j>.jpg``; the examples of a source are consecutive. A source's examples fill
    rows of ``SOURCE_BLOCKS``, its name before the first row. The fragment sets no font size."""
    by_source: dict[str, list[tuple[int, dict]]] = {}
    for number, example in enumerate(examples):
        if len(example["pictures"]) > SOURCE_SLOTS:
            raise ValueError(
                f"a caption with {len(example['pictures'])} pictures does not fit in a block"
            )
        by_source.setdefault(example["source"], []).append((number, example))
    rows = []
    for source, listed in by_source.items():
        for start in range(0, len(listed), SOURCE_BLOCKS):
            chunk = listed[start : start + SOURCE_BLOCKS]
            label = rf"\textbf{{{escape(source)}}}" if start == 0 else ""
            captions = [
                f"\\begin{{minipage}}[b]{{{SOURCE_BLOCK}}}\\raggedright"
                f"\\textit{{{caption_tex(example['text'])}}}\\strut\\end{{minipage}}"
                for _, example in chunk
            ]
            pictures = [
                f"\\begin{{minipage}}[t]{{{SOURCE_BLOCK}}}"
                + f"\\hspace{{{SOURCE_SLOT_GAP}}}%\n".join(
                    _framed(f"figures/{stem}{number}_{j}.jpg", relation, kind, SOURCE_SLOT)
                    for j, (relation, kind) in enumerate(example["pictures"])
                )
                + "\\end{minipage}"
                for number, example in chunk
            ]
            between = f"\\hspace{{{SOURCE_BLOCK_GAP}}}%\n"
            rows.append(
                f"\\noindent\\begin{{minipage}}[b]{{{SOURCE_LABEL}}}{label}\\strut\\end{{minipage}}"
                f"\\hspace{{{SOURCE_LABEL_GAP}}}%\n"
                + between.join(captions)
                + f"\\par\\vspace{{{CAPTION_GAP}}}\n"
                + f"\\noindent\\hspace*{{\\dimexpr{SOURCE_LABEL}+{SOURCE_LABEL_GAP}\\relax}}%\n"
                + between.join(pictures)
                + "\\par"
            )
    return f"\n\\vspace{{{SOURCE_ROW_GAP}}}\n".join(rows) + "\n"
