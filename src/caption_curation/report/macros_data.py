"""Macros of the training data: the statistics of the pairs, how often captions and pictures are
seen and how alike the images of one caption are."""

from __future__ import annotations

from .macro_kit import (
    F0,
    F2,
    F3,
    PCT0,
    PCT1,
    PROFILE,
    cell,
    derived,
    record,
    rows,
    used,
)
from .numbers import Format, Macro
from .paper_layout import (
    MAIN,
    NO_PRICE,
    NO_RENDERS,
    ON_POOL,
    ONE_IMAGE,
    PCMNET,
    REDRAW,
    RELATED_ONE,
    RELATED_TWO,
    SYNC,
)
from .tidy_photos import CAPTION_SIMILARITY, RELATED_SAME_PHOTO
from .tidy_views import (
    CAPTION_RELATED,
    OWN_RELATED_SD,
    REDRAWN,
    UNRELATED,
)

# (kind, macro name part) of the similarities the text names.
SIMILARITY_KINDS = (
    (CAPTION_RELATED, "CaptionRelated"),
    (OWN_RELATED_SD, "OwnRelatedSd"),
    (REDRAWN, "Redrawn"),
    (UNRELATED, "Unrelated"),
)


def _pairs() -> list[Macro]:
    """The statistics of the pairs of the three arms of the data table (COCO) and the sizes of the
    sources."""
    macros = []
    for name, arm in (("Orig", PCMNET), ("Sync", SYNC), ("Ours", MAIN)):
        for column, label, fmt in (
            ("pairs", "pairs", F0),
            ("unique_images", "unique", F0),
            ("effective_images", "effective", F0),
            ("max_reuse", "maxReuse", F0),
        ):
            macros.append(
                record(f"{label}{name}Coco", fmt, "pairs", column, profile="coco", arm=arm)
            )
    macros += [
        record("perCaptionOursCoco", F2, "pairs", "pairs_per_caption", profile="coco", arm=MAIN),
        record("reuseWeightOursCoco", F3, "pairs", "reuse_weight", profile="coco", arm=MAIN),
        record("minKeptScoreCoco", F3, "pairs", "min_score", profile="coco", arm=MAIN),
        record(
            "otherPictures", F0, "pairs", "other_pictures_per_caption", profile="coco", arm=MAIN
        ),
        record("maxReuseNoPriceCoco", F0, "pairs", "max_reuse", profile="coco", arm=NO_PRICE),
        derived(
            "usedShareSyncCoco",
            PCT0,
            "share",
            cell("pairs", "unique_images", profile="coco", arm=SYNC),
            cell("pairs", "pool_images", profile="coco", arm=SYNC),
        ),
        derived("unusedShareSyncCoco", PCT0, "complement", used("usedShareSyncCoco")),
    ]
    macros += [
        record(f"align{name}Coco", F3, "pairs", "mean_score", profile="coco", arm=arm)
        for name, arm in (
            ("Sync", SYNC),
            ("NoRender", NO_RENDERS),
            ("Ours", MAIN),
            ("OnPool", ON_POOL),
            ("OneImage", ONE_IMAGE),
        )
    ]
    macros += [  # the distinct images of a retained caption, of the arms the text compares
        record(f"perCaption{name}Coco", F2, "pairs", "images_per_caption", profile="coco", arm=arm)
        for name, arm in (
            ("RelatedOne", RELATED_ONE),
            ("RelatedTwo", RELATED_TWO),
            ("NoRender", NO_RENDERS),
            ("Redraw", REDRAW),
        )
    ]
    macros.append(
        derived(
            "captionViews",
            F0,
            "views_per_caption",
            cell(
                "hyperparameters",
                "value",
                profile="coco",
                captioner="pcmnet",
                section="derived",
                key="total_steps",
            ),
            cell(
                "hyperparameters",
                "value",
                profile="coco",
                captioner="pcmnet",
                section="pcmnet",
                key="batch_size",
            ),
            cell("pairs", "kept_captions", profile="coco", arm=SYNC),
        )
    )
    macros += [
        record(f"poolCaptions{name}", F0, "pairs", "pairs", profile=profile, arm=PCMNET)
        for name, profile in (
            ("Coco", "coco"),
            ("Flickr", "flickr30k"),
            ("Ccm", "cc3m"),
            ("Ssm", "ss1m"),
        )
    ]
    macros.append(
        derived(
            "poolCaptionsCcmK",
            Format(0, scale=1e-3, suffix="k"),
            "value",
            cell("pairs", "pairs", profile="cc3m", arm=PCMNET),
        )
    )
    macros += [
        record(f"testImages{name}", F0, "benchmarks", "images", profile="coco", benchmark=bench)
        for name, bench in (("Coco", "coco"), ("Nocaps", "nocaps"))
    ]
    macros.append(
        record(
            "testImagesFlickr",
            F0,
            "benchmarks",
            "images",
            profile="flickr30k",
            benchmark="flickr30k",
        )
    )
    macros += [
        derived("sourceCount", F0, "distinct", rows("pairs", "profile")),
        derived("captionerCount", F0, "distinct", rows("results_long", "captioner")),
        derived("testSetCount", F0, "distinct", rows("benchmarks", "benchmark", profile="coco")),
    ]
    return macros


def _views() -> list[Macro]:
    """The similarities the text names (COCO): a caption and the caption of its related image,
    the main arm's own and related image from Stable Diffusion, a caption's two Stable Diffusion
    images and two unrelated images of the pool."""
    return [
        record(
            f"sim{name}Coco", F2, "view_similarity", "mean_similarity", profile="coco", kind=kind
        )
        for kind, name in SIMILARITY_KINDS
    ]


def _exposure() -> list[Macro]:
    macros = [
        record(
            "singleShareOursCoco",
            PCT1,
            "exposure",
            "share_of_kept_captions",
            profile="coco",
            arm=MAIN,
            pictures_per_caption=1,
        ),
        record(
            "singleSampleShareOursCoco",
            PCT1,
            "exposure",
            "share_of_samples",
            profile="coco",
            arm=MAIN,
            pictures_per_caption=1,
        ),
        derived(
            "manySampleShareOursCoco",
            PCT1,
            "total",
            cell("exposure", "share_of_samples", profile="coco", arm=MAIN, pictures_per_caption=4),
            cell("exposure", "share_of_samples", profile="coco", arm=MAIN, pictures_per_caption=5),
        ),
        derived(
            "manyShareOursCoco",
            PCT1,
            "total",
            cell(
                "exposure",
                "share_of_kept_captions",
                profile="coco",
                arm=MAIN,
                pictures_per_caption=4,
            ),
            cell(
                "exposure",
                "share_of_kept_captions",
                profile="coco",
                arm=MAIN,
                pictures_per_caption=5,
            ),
        ),
        derived(
            "longSampleShareOursCoco",
            PCT1,
            "long_sample_share",
            rows("exposure", profile="coco", arm=MAIN),
        ),
        derived(
            "longSampleShareOnPoolCoco",
            PCT1,
            "long_sample_share",
            rows("exposure", profile="coco", arm=ON_POOL),
        ),
        record(
            "longShareSyncCoco",
            PCT1,
            "exposure",
            "share_long_captions",
            profile="coco",
            arm=SYNC,
            pictures_per_caption=1,
        ),
        record(
            "longMinWordsCoco",
            F0,
            "exposure",
            "long_caption_min_words",
            profile="coco",
            arm=MAIN,
            pictures_per_caption=1,
        ),
    ]
    return macros


def _photos() -> list[Macro]:
    """In the sources whose captions were written for photographs: the share of the main arm's
    related pairs whose two captions describe one photograph, and the similarity of two captions
    of one photograph."""
    macros = []
    for source in ("coco", "flickr30k"):
        macros += [
            record(
                f"samePhotoRelatedShare{PROFILE[source]}",
                PCT1,
                "same_photo",
                "value",
                profile=source,
                measure=RELATED_SAME_PHOTO,
            ),
            record(
                f"simSamePhotoCaptions{PROFILE[source]}",
                F2,
                "same_photo",
                "value",
                profile=source,
                measure=CAPTION_SIMILARITY,
            ),
        ]
    return macros


def _flows() -> list[Macro]:
    """The mean round-trip score of the related pairs each flow of the main arm places (COCO)."""
    return [
        record(f"scoreFlow{word}Coco", F3, "related_flows", "mean_score", profile="coco", flow=flow)
        for flow, word in ((1, "One"), (2, "Two"), (3, "Three"))
    ]


MACROS = [*_pairs(), *_exposure(), *_views(), *_photos(), *_flows()]
