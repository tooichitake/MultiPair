"""What ``pairing.multi_image.build_pairs`` returns: the pairs of an arm, the sets they came from
and a typed summary of the counts (written as ``summary.json`` by the pairing stage).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..data.pairs import ROLE_OTHER, ROLE_OWN, Pairs
from ..metrics.reuse import reuse_statistics
from .construction import Construction

if TYPE_CHECKING:  # the flow (numba) is not needed to read a result
    from ..assignment.knee import TradeoffPoint


@dataclass(frozen=True)
class PairingSummary:
    """Counts of one construction, under the names of the study's pair-set records where they
    exist. The role fields are ``None`` for pairs without a role column (construction
    ``argmax``)."""

    construction: Construction
    captions: int
    min_score: float
    cut_score: float
    keep_count: int
    reuse_weight: float | None  # None: the construction has no flow (``argmax``)
    reuse_weight_searched: bool  # False: the weight was given or there is none
    weights_solved: tuple[float, ...]  # the weights of the search, ascending in solve order
    first_flow_pairs: int  # captions that stayed in the first pass (the flow; ``argmax``: all)
    first_flow_left: int  # captions that left it (``argmax``: none)
    kept_pairs: int
    pairs: int
    captions_with_pairs: int
    pictures_per_caption: dict[str, int]  # number of pictures -> number of captions
    render_share: float  # share of the pairs whose picture is a render
    effective_images: float
    max_reuse: int
    own_pairs: int | None = None
    other_pairs: int | None = None
    own_pair_share: float | None = None
    captions_with_own: int | None = None
    captions_with_other: int | None = None
    captions_with_both: int | None = None
    mean_round_trip_own: float | None = None
    mean_round_trip_other: float | None = None

    def to_record(self) -> dict[str, Any]:
        """The JSON-ready form."""
        return asdict(self)


@dataclass(frozen=True)
class PairingResult:
    """The pairs of an arm and the intermediate sets they come from (union image rows: the SD
    picture of caption r is r, a render is ``pool_images`` + its position in the pool)."""

    pairs: Pairs  # the arm's training pairs, by the construction
    first_pairs: Pairs  # every pair of the first pass (flow or argmax), one per caption that stayed
    kept_pairs: Pairs  # the first-flow pairs SynC's count keeps (one picture per caption)
    kept_rows: np.ndarray  # caption rows of ``kept_pairs``
    construction: Construction
    reuse_weight: float | None  # None for ``argmax``
    min_score: float
    cut_score: float
    keep_count: int
    other_pictures: int  # flows of the other pictures (unused by ``argmax``, which has none)
    # the pairs before ``one_image`` replaced each by its caption's best pair; None for the others
    collapsed_from: Pairs | None
    points: list[TradeoffPoint]  # the solved points of the weight search (empty: weight given)
    summary: PairingSummary


def summarize(
    pairs: Pairs,
    *,
    first_pairs: Pairs,
    kept_pairs: Pairs,
    num_captions: int,
    image_count: int,
    construction: Construction,
    min_score: float,
    cut_score: float,
    keep_count: int,
    reuse_weight: float | None,
    weights_solved: Sequence[float],
) -> PairingSummary:
    """The counts of a construction. ``pictures_per_caption`` counts the distinct pictures of a
    caption (its pairs, but one for a caption of ``one_image``, whose pairs repeat one picture);
    the other counts are counts of pairs, the samples the training draws."""
    reuse = reuse_statistics(pairs.image_row, num_images=image_count)
    distinct = np.unique(pairs.caption_row.astype(np.int64) * image_count + pairs.image_row)
    _, per_caption = np.unique(distinct // image_count, return_counts=True)
    sizes, sizes_count = np.unique(per_caption, return_counts=True)
    counts: dict[str, Any] = {
        "construction": construction,
        "captions": num_captions,
        "min_score": min_score,
        "cut_score": cut_score,
        "keep_count": keep_count,
        "reuse_weight": reuse_weight,
        "reuse_weight_searched": bool(weights_solved),
        "weights_solved": tuple(float(weight) for weight in weights_solved),
        "first_flow_pairs": len(first_pairs),
        "first_flow_left": num_captions - len(first_pairs),
        "kept_pairs": len(kept_pairs),
        "pairs": len(pairs),
        "captions_with_pairs": len(per_caption),
        "pictures_per_caption": {
            str(size): int(count) for size, count in zip(sizes, sizes_count, strict=True)
        },
        "render_share": float(pairs.origin.mean()),
        "effective_images": float(reuse.effective_images),
        "max_reuse": int(reuse.max_reuse),
    }
    if pairs.role is not None:
        own, other = pairs.role == ROLE_OWN, pairs.role == ROLE_OTHER
        counts.update(
            own_pairs=int(own.sum()),
            other_pairs=int(other.sum()),
            own_pair_share=float(own.mean()),
            captions_with_own=len(np.unique(pairs.caption_row[own])),
            captions_with_other=len(np.unique(pairs.caption_row[other])),
            captions_with_both=len(
                np.intersect1d(pairs.caption_row[own], pairs.caption_row[other])
            ),
            mean_round_trip_own=float(pairs.score[own].mean()) if own.any() else None,
            mean_round_trip_other=float(pairs.score[other].mean()) if other.any() else None,
        )
    return PairingSummary(**counts)
