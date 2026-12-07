"""The audit panel of one arm: which (caption, picture) pairs are rated, and the items they make.

The audit looks at the *training pairs* of an arm's refined dataset, not at what a captioner
writes. The unit is the (caption, picture) pair. A panel has these strata:

``sample``  the arm's pairs of the first captions of one seeded order of all captions (whole
            captions, so a caption's own and other pictures stay together);
``own``     the pairs of ``sample`` whose picture was drawn from the caption's own text (role 1);
``other``   the pairs of ``sample`` whose picture was drawn for another caption (role 2);
``render``  pairs whose picture is a render, from the first captions of the same order that have
            one;
``render_own``    the pairs of ``render`` with role 1 (the render was drawn from the caption's own
            text);
``render_other``  the pairs of ``render`` with role 2 (the render was drawn for another caption).

The two renderers are compared on ``render_own``, the caption's own render. ``own`` / ``other``
and ``render_own`` / ``render_other`` exist for an arm with a role column only.

Every stratum also lists the *control* arm's pair (SynC's by default) of the same captions, so the
alignment cost of the arm's pictures is read against the control and, inside the arm, against its
own pictures. The panel depends on the arm's pairs, the control's pairs and the seed alone, never
on which other arms exist.

An item is one (method, pair) of a stratum; the distinct (caption row, picture) pairs behind the
items are what the judge and the human raters see, so a pair that several arms or strata share is
rated once. Nothing here knows run directories.
"""

from __future__ import annotations

import hashlib
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..data.pairs import RENDER, ROLE_OTHER, ROLE_OWN, Pairs
from ..data.tables import CaptionTable, ImageTable

SAMPLE, OWN, OTHER, RENDER_STRATUM = "sample", "own", "other", "render"
RENDER_OWN, RENDER_OTHER = "render_own", "render_other"
ORDER_STREAM = "caption-order"
NO_ROLE = 0  # the role of a pair of an arm that has no role column


@dataclass(frozen=True)
class Pictures:
    """Where the pictures of an arm's image index are and what names them.

    Row ``i`` is a picture of the SD pool when ``i < num_pool`` and a render after that (the
    union index of the pairing stage). ``ids`` name the picture (the SHA-256 of its file), so an
    arm that holds another arm's picture under its own path still has the same pair."""

    paths: Sequence[str]
    ids: Sequence[str]


def picture_index(
    pool: ImageTable, render_paths: Sequence[str] = (), render_ids: Sequence[str] = ()
) -> Pictures:
    """The pictures of the pool, then the renders of an arm in the order of its image index."""
    if len(render_paths) != len(render_ids):
        raise ValueError("Every render needs a path and an id")
    ids = [digest or name for name, digest in zip(pool.ids, pool.sha256, strict=True)]
    return Pictures([*pool.paths, *render_paths], [*ids, *render_ids])


def pair_key(caption_row: int, image_id: str) -> str:
    """The key of a distinct (caption row, picture) pair, shared by every arm that uses it, also
    when an arm holds the picture under its own path (a reused, hard-linked file)."""
    digest = hashlib.sha1(str(image_id).encode("utf-8")).hexdigest()[:12]
    return f"pair:{int(caption_row)}:{digest}"


def caption_order(seed: int, num_captions: int) -> np.ndarray:
    """The one seeded order of all captions that every arm and every stratum reads from the front,
    so two arms share the captions both pair and a smaller panel is a prefix of a larger one."""
    return np.random.default_rng([seed, zlib.crc32(ORDER_STREAM.encode())]).permutation(
        num_captions
    )


def first_captions(order: np.ndarray, pair_counts: np.ndarray, size: int) -> np.ndarray:
    """The caption rows (in ``order``) whose eligible pairs fit into ``size`` pairs together:
    whole captions from the front of the order, skipping captions with no eligible pair.
    ``pair_counts[row]`` is the number of eligible pairs of the caption."""
    eligible = order[pair_counts[order] > 0]
    return eligible[np.cumsum(pair_counts[eligible]) <= size]


@dataclass(frozen=True)
class Selection:
    """One stratum: its caption rows (sorted) and the positions of the arm's pairs and of the
    control's pairs (in each ``Pairs``) that it holds."""

    caption_rows: np.ndarray
    arm_positions: np.ndarray
    control_positions: np.ndarray


def _selection(
    arm_positions: np.ndarray,
    pairs: Pairs,
    control: Pairs | None,
    num_captions: int,
) -> Selection:
    """The stratum of the arm's pairs at ``arm_positions`` and the control's pairs of the same
    captions."""
    rows = np.unique(pairs.caption_row[arm_positions]).astype(np.int64)
    control_positions = np.empty(0, dtype=np.int64)
    if control is not None:
        wanted = np.zeros(num_captions, dtype=bool)
        wanted[rows] = True
        control_positions = np.flatnonzero(wanted[control.caption_row])
    return Selection(rows, np.asarray(arm_positions, dtype=np.int64), control_positions)


def panel_strata(
    pairs: Pairs,
    control: Pairs | None,
    *,
    sample_pairs: int,
    render_pairs: int,
    seed: int,
    num_captions: int,
) -> dict[str, Selection]:
    """The strata of one arm's panel (a stratum with no pair is left out): ``sample`` and, for an
    arm with a role column, its ``own`` and ``other`` views; ``render`` for an arm with renders and,
    with a role column, its ``render_own`` and ``render_other`` views.
    ``control`` is the control arm's pairs (None for the control itself)."""
    order = caption_order(seed, num_captions)
    rows = pairs.caption_row.astype(np.int64)
    strata: dict[str, Selection] = {}

    def draw(eligible: np.ndarray, size: int) -> np.ndarray:
        counts = np.bincount(rows[eligible], minlength=num_captions)
        chosen = np.zeros(num_captions, dtype=bool)
        chosen[first_captions(order, counts, size)] = True
        return np.flatnonzero(eligible & chosen[rows])

    def add(name: str, positions: np.ndarray, views: tuple[tuple[str, int], ...]) -> None:
        """The stratum ``name`` of ``positions`` and its views by role."""
        if not positions.size:
            return
        strata[name] = _selection(positions, pairs, control, num_captions)
        if pairs.role is not None:
            for view_name, role in views:
                view = positions[pairs.role[positions] == role]
                if view.size:
                    strata[view_name] = _selection(view, pairs, control, num_captions)

    if sample_pairs > 0:
        add(
            SAMPLE,
            draw(np.ones(len(pairs), dtype=bool), sample_pairs),
            ((OWN, ROLE_OWN), (OTHER, ROLE_OTHER)),
        )
    if render_pairs > 0:
        add(
            RENDER_STRATUM,
            draw(pairs.origin == RENDER, render_pairs),
            ((RENDER_OWN, ROLE_OWN), (RENDER_OTHER, ROLE_OTHER)),
        )
    return strata


@dataclass(frozen=True)
class PanelItem:
    """One pair of one method in the panel, listed in every stratum that holds it.

    ``role`` is 1 (the caption's own picture), 2 (another caption's) or 0 (the method has no
    role column, e.g. the control); ``is_render`` says whether the picture is a render."""

    key: str
    method: str
    caption_row: int
    caption: str
    image_path: str
    image_id: str
    is_render: bool
    role: int
    strata: tuple[str, ...]
    pair_key: str


def panel_items(
    method: str,
    control_method: str | None,
    pairs: Pairs,
    control: Pairs | None,
    strata: Mapping[str, Selection],
    captions: CaptionTable,
    pictures: Pictures,
) -> list[PanelItem]:
    """One item per distinct (method, pair) of the strata, strata and methods in order; ``strata``
    of an item lists every stratum that holds it. The control's pictures are pool pictures."""
    members: dict[tuple[str, int], list[str]] = {}
    for stratum, selection in strata.items():
        for position in selection.arm_positions:
            members.setdefault((method, int(position)), []).append(stratum)
        for position in selection.control_positions:
            members.setdefault((control_method or "", int(position)), []).append(stratum)
    items = []
    for (name, position), names in members.items():
        source = pairs if name == method else control
        if source is None:
            raise ValueError(f"The panel names a pair of {name!r}, whose pairs were not given")
        row, image = int(source.caption_row[position]), int(source.image_row[position])
        image_id = pictures.ids[image]
        items.append(
            PanelItem(
                key=f"{name}:{row}:{image}",
                method=name,
                caption_row=row,
                caption=captions.texts[row],
                image_path=pictures.paths[image],
                image_id=image_id,
                is_render=bool(source.origin[position] == RENDER),
                role=NO_ROLE if source.role is None else int(source.role[position]),
                strata=tuple(names),
                pair_key=pair_key(row, image_id),
            )
        )
    return items


@dataclass
class PairEntry:
    """A distinct (caption row, picture) pair and everything that stands for it: the keys of its
    items, their methods and strata, the role each method gives it, and which methods hold it in
    which stratum. The unit of the judge rows and of the human export."""

    key: str
    caption_row: int
    caption: str
    image_path: str
    is_render: bool
    items: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    strata: list[str] = field(default_factory=list)
    roles: dict[str, int] = field(default_factory=dict)
    methods_by_stratum: dict[str, list[str]] = field(default_factory=dict)


def distinct_pairs(items: Iterable[PanelItem]) -> list[PairEntry]:
    """The distinct (caption row, picture) pairs of the items in order of first use."""
    pairs: dict[str, PairEntry] = {}
    for item in items:
        entry = pairs.setdefault(
            item.pair_key,
            PairEntry(
                item.pair_key, item.caption_row, item.caption, item.image_path, item.is_render
            ),
        )
        entry.items.append(item.key)
        if item.method not in entry.methods:
            entry.methods.append(item.method)
        entry.roles[item.method] = item.role
        for stratum in item.strata:
            if stratum not in entry.strata:
                entry.strata.append(stratum)
            holders = entry.methods_by_stratum.setdefault(stratum, [])
            if item.method not in holders:
                holders.append(item.method)
    for entry in pairs.values():
        entry.methods_by_stratum = {k: sorted(v) for k, v in entry.methods_by_stratum.items()}
    return list(pairs.values())


def rating_of(records: Mapping[str, dict], item: PanelItem) -> dict | None:
    """The audit record of an item: its pair's record, else None."""
    return records.get(item.pair_key)


def strata_items(items: Iterable[PanelItem]) -> dict[str, dict[str, list[PanelItem]]]:
    """stratum -> method -> items."""
    result: dict[str, dict[str, list[PanelItem]]] = {}
    for item in items:
        for stratum in item.strata:
            result.setdefault(stratum, {}).setdefault(item.method, []).append(item)
    return result
