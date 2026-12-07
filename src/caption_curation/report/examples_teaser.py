"""The rows of the teaser: one caption with the pictures SynC and the main arm pair it with, and
the picture SynC pairs with the most captions.

The caption is registered by its row in ``examples.json``. Its pictures are read from the records
of the arms: its own pool picture and its own render (the pictures the main arm's pairs call
``own``, with ``paired`` telling whether the arm kept the picture), the pictures of other captions
the main arm pairs it with (``related``, in the order of their rank), the one picture SynC pairs
it with, and SynC's most reused picture with the number of captions that use it. Which captions
the figure shows next to that picture is a rule too (the two lowest caption rows, fewer when
fewer use it), and the number of the others is the use count less those shown.
"""

from __future__ import annotations

import numpy as np

from .errors import BadInputError
from .examples_rules import TEASER as FIGURE
from .examples_table import PICTURE, gain_at, make_row, picture_columns
from .outputs import BuildContext, Row
from .paper_layout import FULL, MAIN, SYNC
from .pictures import Pictures

OWN, RELATED = 1, 2  # the ``role`` column of the main arm's pairs
SHOWN_CAPTIONS = 2  # captions the figure shows next to SynC's most reused picture


def _sorted_pairs(pairs: dict, caption_row: int, role: int) -> list[int]:
    """The pair indices of a caption with a role, in the order of their candidate rank."""
    found = np.flatnonzero((pairs["caption_row"] == caption_row) & (pairs["role"] == role))
    return [int(i) for i in found[np.argsort(pairs["rank"][found], kind="stable")]]


def teaser_rows(ctx: BuildContext, pictures: Pictures, caption_row: int) -> list[Row]:
    records, profile = ctx.records, pictures.profile
    main = pictures.arm(MAIN)
    pairs = records.get(profile, "pairing_pairs", arm=MAIN)
    sync = records.get(profile, "baseline_pairs", method=SYNC)
    gain = records.get(profile, "render_gain", arm=FULL)
    own, related = (
        _sorted_pairs(pairs, caption_row, OWN),
        _sorted_pairs(pairs, caption_row, RELATED),
    )
    kept = {int(pairs["image_row"][i]) for i in own}
    sd_row, position = caption_row, main.position(caption_row)
    render_row = None if position is None else main.pool_size + position
    stray = kept - {sd_row, render_row}
    if stray:
        raise BadInputError(
            f"04_pairing/{MAIN}/pairs.npz",
            f"pairs the caption {caption_row} with the own pictures {sorted(stray)}, which are "
            "neither its pool picture nor its render",
            repair="Run stage 04 of the arm again",
        )
    own_sd, own_render = gain_at(gain, caption_row, FULL)
    related_rows = [int(pairs["image_row"][i]) for i in related]
    shown = main.of_image_rows(
        [row for row in [sd_row, render_row, *related_rows] if row is not None]
    )
    # SynC: the picture it pairs the caption with, and its most reused picture
    chosen = np.flatnonzero(sync["caption_row"] == caption_row)
    if len(chosen) > 1:
        raise BadInputError(
            f"02_features_assignment/methods/{SYNC}/pairs.npz",
            f"pairs the caption {caption_row} {len(chosen)} times",
            repair="Run stage 02 again",
        )
    uses = np.bincount(sync["image_row"])
    reused = int(np.argmax(uses))  # the lowest row among the most used
    users = np.sort(sync["caption_row"][sync["image_row"] == reused])
    shown_users = [int(row) for row in users[:SHOWN_CAPTIONS]]  # fewer if fewer use it
    sync_rows = [int(sync["image_row"][chosen[0]])] if len(chosen) else []
    sd_pictures = pictures.pool([*sync_rows, reused])
    texts = records.rows(profile, "captions", [caption_row, *shown_users])
    rows = [make_row(FIGURE, 0, "caption", "caption", caption_row=caption_row)]
    rows[0]["text"] = texts[caption_row]["text"]
    rows.append(
        make_row(
            FIGURE,
            0,
            "own_sd",
            PICTURE,
            relation="own",
            paired=int(sd_row in kept),
            image_row=sd_row,
            siglip2=own_sd,
            **picture_columns(shown[sd_row]),
        )
    )
    if render_row is not None:
        rows.append(
            make_row(
                FIGURE,
                0,
                "own_render",
                PICTURE,
                relation="own",
                paired=int(render_row in kept),
                image_row=render_row,
                siglip2=own_render,
                **picture_columns(shown[render_row]),
            )
        )
    for number, (index, image_row) in enumerate(zip(related, related_rows, strict=True), start=1):
        rows.append(
            make_row(
                FIGURE,
                0,
                f"related{number}",
                PICTURE,
                relation="related",
                paired=1,
                rank=int(pairs["rank"][index]),
                image_row=image_row,
                **picture_columns(shown[image_row]),
            )
        )
    for image_row in sync_rows:
        rows.append(
            make_row(
                FIGURE,
                0,
                "sync",
                PICTURE,
                relation="sync",
                paired=1,
                rank=int(sync["rank"][chosen[0]]),
                image_row=image_row,
                **picture_columns(sd_pictures[image_row]),
            )
        )
    rows.append(
        make_row(
            FIGURE,
            0,
            "reused",
            PICTURE,
            relation="reused",
            image_row=reused,
            uses=len(users),
            other_captions=len(users) - len(shown_users),
            **picture_columns(sd_pictures[reused]),
        )
    )
    for number, row in enumerate(shown_users, start=1):
        text = texts[row]["text"]
        rows.append(
            make_row(FIGURE, 0, f"reused_caption{number}", "caption", caption_row=row, text=text)
        )
    return rows
