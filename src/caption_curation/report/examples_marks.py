"""The words of a caption the example figure marks: the CHAIR synonyms of the objects the CHAIR
record lists as hallucinated for the image.

The mark is native, not typed by eye: stage 06 wrote ``chair__hallucinated`` (the COCO categories
the caption mentions that none of the image's references mention) for the caption it scored, and
``metrics.concepts.object_mentions`` says which words of the caption name which category (the
synonym list of the CHAIR metric itself). Every word that names a hallucinated category is marked,
so a caption that says "bus" twice has both words marked.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..metrics.concepts import object_mentions
from .errors import BadInputError


def marked_spans(
    text: str, hallucinated: Sequence[str], mentioned: Sequence[str], *, where: str
) -> list[tuple[int, int]]:
    """The character spans of ``text`` that name a hallucinated category, in reading order.

    ``hallucinated`` and ``mentioned`` are the CHAIR record's lists for the caption; the caption
    must mention exactly the categories the record says (else the record was made from other
    captions than the ones the figure shows)."""
    if len(text.lower()) != len(text):
        raise BadInputError(
            where,
            f"the caption {text!r} changes its length when lower-cased, so the marks of its words "
            "cannot be placed",
            repair="Use a caption in plain lower-case or ASCII text",
        )
    mentions = object_mentions(text)
    found = sorted({category for _, _, category in mentions})
    if found != sorted(mentioned) or not set(hallucinated) <= set(found):
        raise BadInputError(
            where,
            f"the caption {text!r} mentions {found}, the CHAIR record lists {sorted(mentioned)} "
            f"mentioned and {sorted(hallucinated)} hallucinated",
            repair="Run stage 06 of the arm again: the extended record and the predictions are "
            "of different windows",
        )
    return [(start, end) for start, end, category in mentions if category in hallucinated]
