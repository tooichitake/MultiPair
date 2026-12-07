"""What the paper is about, spelled once: its arms, caption sources, test sets and settings.

Every table, figure and macro module takes these names from here, so an arm or a setting added to
the paper changes one place. The arm ids are the registry's; the arms of the component and design
tables, which the registry does not name as constants, are spelled here and nowhere else.
"""

from __future__ import annotations

from .. import registry
from ..registry import MAIN_METHOD, METHODS, PCMNET_METHOD, RANDOM_METHOD, SYNC_METHOD

# The arms of the comparison: the source's own pairs, SynC's refinement of them (the control of
# every paired comparison) and the main method.
MAIN, SYNC, PCMNET = MAIN_METHOD, SYNC_METHOD, PCMNET_METHOD
# The three arms of the results tables, in the order of their rows.
CORE = (PCMNET, SYNC, MAIN)
# The arms of the component and design tables.
NO_RENDERS, ON_POOL, NO_PRICE = "repair_no_render", "repair_argmax", "repair_no_reuse"
RANDOM, REDRAW = RANDOM_METHOD, "repair_sd14"
# The control arms of the sampling question (registry order): fewer pictures of other captions, and
# every caption's pairs collapsed to its best pair. They train under a protocol record of their own.
RELATED_ONE, RELATED_TWO, ONE_IMAGE = "repair_related1", "repair_related2", "repair_one_image"
CONTROLS = (RELATED_ONE, RELATED_TWO, ONE_IMAGE)
# The arm that renders every caption, by recipe: its stage 04 holds the gain of every render, which
# the selection analysis measures.
FULL = next(
    spec.name
    for spec in METHODS
    if spec.pairing is not None and spec.pairing.selection.renders_every_caption
)
# The rows of the component table (the ladder from SynC to the main arm, then the control arm that
# keeps the main arm's sampling and one image per caption), of the design table (the main arm and
# its variants) and of the per-seed table of the ladder and the design (the control arms follow as
# a block of their own), in order.
# The original pool's two arms (SynC, multi-image pairing on the original images): a series of
# the analysis figure.
ORIGINAL_POOL = (SYNC, NO_RENDERS)
COMPONENT_ARMS = (SYNC, ON_POOL, NO_RENDERS, MAIN)
COMPONENT_CONTROL = ONE_IMAGE
DESIGN_ARMS = (MAIN, NO_PRICE, RANDOM, FULL, REDRAW)
SEED_ARMS = (
    PCMNET,
    *(arm for arm in dict.fromkeys((*COMPONENT_ARMS, *DESIGN_ARMS)) if arm not in CONTROLS),
)
# The arms of the related-images panels of the analysis figure, by growing number of related
# images per caption (0 to 3): the extended pool (the original pictures and the renders).
EXTENDED_POOL = (ON_POOL, RELATED_ONE, RELATED_TWO, MAIN)

# The captioner of the tables of the paper: the first registered; the second has the table of its
# own (``tab_viecap``) and the extra rows of the reproduction table.
MAIN_CAPTIONER, SECOND_CAPTIONER = registry.CAPTIONER_NAMES[:2]

SOURCE_TITLES = {"coco": "COCO", "flickr30k": "Flickr30k", "cc3m": "CC3M", "ss1m": "SS1M"}
PAPER_SOURCES = tuple(SOURCE_TITLES)  # the four caption sources, in the paper's column order
COCO = PAPER_SOURCES[0]  # the source of the paper's main tables
TESTS = ("coco", "flickr30k", "nocaps")  # the test sets of the COCO-trained models

# The (source, test domain) settings of the paper, in its order: trained on COCO and read on its
# three tests and the three NoCaps subsets, then the other sources on their tests.
SETTINGS = (
    ("coco", "coco"),
    ("coco", "flickr30k"),
    ("coco", "nocaps"),
    ("coco", "nocaps-in"),
    ("coco", "nocaps-near"),
    ("coco", "nocaps-out"),
    ("flickr30k", "flickr30k"),
    ("flickr30k", "coco"),
    ("cc3m", "coco"),
    ("ss1m", "coco"),
)
NOCAPS_SUBSETS = ("nocaps-in", "nocaps-near", "nocaps-out")
# The test set that is a caption source's own benchmark (the first setting of the source).
OWN_TEST = {
    source: next(test for name, test in SETTINGS if name == source) for source in SOURCE_TITLES
}
# The settings of the tables, which read a test set as a whole.
TABLE_SETTINGS = tuple(item for item in SETTINGS if item[1] not in NOCAPS_SUBSETS)
# The (captioner, source, test domain) settings of the per-seed comparison of the core arms: the
# main captioner in every table setting of the other sources (its COCO settings are the first
# columns of the per-seed table of every COCO arm), then the second captioner on the tests of the
# COCO profile.
SEED_SETTINGS = (
    *((MAIN_CAPTIONER, profile, domain) for profile, domain in TABLE_SETTINGS if profile != COCO),
    *((name, COCO, domain) for name in registry.CAPTIONER_NAMES[1:] for domain in TESTS),
)
# The settings in which the test set is not the source's own, in the order the text names them.
CROSS_DOMAIN = (
    ("coco", "flickr30k"),
    ("flickr30k", "coco"),
    ("coco", "nocaps"),
    ("cc3m", "coco"),
    ("ss1m", "coco"),
)
