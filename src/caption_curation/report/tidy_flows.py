"""The related pairs of the main arm by the flow that placed them (``related_flows``).

The main arm gives every retained caption its pictures of other captions in ``other_pictures``
flows, one picture per caption and flow; the control arms that ask for fewer pictures of other
captions (``PairingRecipe.other_pictures`` 1 and 2) run the first flows only, so the related pairs
of the control with ``k`` pictures are the related pairs of the first ``k`` flows. A related pair
(``role`` 2 of ``pairs.npz``) of the main arm belongs to flow ``k`` when the control with ``k``
pictures holds it and the one with ``k - 1`` does not (the main arm itself closes the ladder). The
ladder must be nested (``BadInputError`` otherwise). One row per flow: its pairs and their mean
round-trip score.
"""

from __future__ import annotations

import numpy as np

from ..registry import method_spec
from .errors import BadInputError
from .outputs import BuildContext, Built, Row
from .paper_layout import COCO, MAIN, RELATED_ONE, RELATED_TWO
from .study import Profile

RELATED_PAIR = 2  # the ``role`` of a related image in ``pairs.npz``
LADDER = (RELATED_ONE, RELATED_TWO, MAIN)  # by growing number of pictures of other captions


def _related(pairs: dict[str, np.ndarray], stride: int) -> tuple[np.ndarray, np.ndarray]:
    """The keys (caption row x ``stride`` + image row) and scores of an arm's related pairs."""
    related = pairs["role"] == RELATED_PAIR
    key = pairs["caption_row"][related].astype(np.int64) * stride + pairs["image_row"][related]
    return key.astype(np.int64), pairs["score"][related].astype(np.float64)


def _ladder(profile: Profile) -> list[tuple[int, str]]:
    """(pictures of other captions, arm) of the ladder, which must count 1, 2, ... in order."""
    ladder = [(method_spec(arm).pairing.other_pictures, arm) for arm in LADDER]
    if [count for count, _ in ladder] != list(range(1, len(ladder) + 1)):
        raise BadInputError(
            f"{profile.source}: the arms {list(LADDER)}",
            f"ask for {[count for count, _ in ladder]} pictures of other captions, not 1, 2, ...",
            repair="Register control arms with one picture of other captions fewer each",
        )
    return ladder


def related_flows(ctx: BuildContext) -> Built:
    """The related pairs of the main arm of the COCO study by flow."""
    profile = ctx.study.profile(COCO)
    ladder = _ladder(profile)
    pairs = {arm: ctx.records.get(profile, "pairing_pairs", arm=arm) for _, arm in ladder}
    stride = 1 + max(int(columns["image_row"].max()) for columns in pairs.values())
    main_key, main_score = _related(pairs[MAIN], stride)
    if len(np.unique(main_key)) != len(main_key):
        raise BadInputError(
            f"{profile.source}/04_pairing/{MAIN}/pairs.npz",
            "holds a related pair twice",
            repair="Run stage 04 of the arm again",
        )
    flow = np.zeros(len(main_key), dtype=np.int64)  # 0: not placed yet
    earlier = np.empty(0, dtype=np.int64)
    for count, arm in ladder:
        key, _ = _related(pairs[arm], stride)
        if not (np.isin(earlier, key).all() and np.isin(key, main_key).all()):
            raise BadInputError(
                f"{profile.source}/04_pairing/{arm}/pairs.npz",
                f"its related pairs are not those of the arm with one picture fewer plus more of "
                f"{MAIN}'s",
                repair="Run stage 04 of the control arms and of the main arm again",
            )
        flow[(flow == 0) & np.isin(main_key, key)] = count
        earlier = key
    rows: list[Row] = []
    for count, _ in ladder:
        scores = main_score[flow == count]
        rows.append(
            {
                "profile": profile.source,
                "arm": MAIN,
                "flow": count,
                "pairs": len(scores),
                "mean_score": float(scores.mean()) if len(scores) else None,
            }
        )
    return Built({"related_flows": rows})
