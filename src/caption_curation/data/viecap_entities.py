"""The entities of a training caption: the release's filter of its noun lemmas and the entity table.

ViECap writes the nouns of a training caption (``data.viecap_nouns``) into its hard prompt after a
filter (``utils.py::entities_process`` with ``CaptionsDataset.py``): only the first
``max_num_of_entities`` nouns of the caption are looked at; a person word (``man``, ``woman``,
``child`` ...) becomes ``person``; any other noun stays when it has more than one character, is no
stop word and is a single-word object of the Visual Genome vocabulary of the release. The drop of
every remaining entity with probability ``mask_probability`` and the removal of duplicates come
after this filter, at every training step (``training.viecap_batches``).

The release keeps the nouns of a caption in ``list(set(...))``, an order that depends on the hash
seed of the Python process; here they are in caption order at their first occurrence, so that the
first ``max_entities`` are the same in every run. ``lemma_table`` indexes the entities of the
captions by a table built from the captions themselves.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence

from .viecap_stopwords import STOPWORDS

PERSON = "person"
PEOPLE_WORDS = frozenset(
    (
        "people",
        "person",
        "man",
        "men",
        "woman",
        "women",
        "adult",
        "boy",
        "girl",
        "kid",
        "children",
        "child",
        "baby",
        "guy",
        "player",
        "male",
        "female",
        "worker",
    )
)


def release_entities(
    lemmas: Sequence[str], objects: Collection[str], *, max_entities: int
) -> tuple[str, ...]:
    """The entities of a caption that may enter its prompt, in caption order.

    ``lemmas`` are the distinct noun lemmas of the caption in caption order, ``objects`` the
    single-word Visual Genome objects. A person word is returned as ``person`` (several person
    words give several entries: each one is dropped or kept on its own at a training step, and
    the duplicates are merged after that).
    """
    kept: list[str] = []
    for lemma in lemmas[:max_entities]:
        if lemma in PEOPLE_WORDS:
            kept.append(PERSON)
        elif len(lemma) > 1 and lemma not in STOPWORDS and lemma in objects:
            kept.append(lemma)
    return tuple(kept)


def lemma_table(lemma_lists: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], list[list[int]]]:
    """The entity table of a caption table and the table indices of every caption's entities.

    The table lists the distinct entities by descending number of captions that contain them, ties
    alphabetically; it is the entity table the entity ids of the arrays index. An entity listed
    twice in a caption has both entries in the caption's list and counts the caption once.
    """
    counts = Counter(lemma for lemmas in lemma_lists for lemma in set(lemmas))
    table = tuple(sorted(counts, key=lambda lemma: (-counts[lemma], lemma)))
    index = {lemma: position for position, lemma in enumerate(table)}
    return table, [[index[lemma] for lemma in lemmas] for lemmas in lemma_lists]
