"""The pair constructions an arm can name, and the two fixed rules of the method's pairing.

``multi_image`` is the method: a first exact flow, SynC's retention, each kept caption's own
pictures and pictures of other captions. ``multi_image_no_reuse`` is the same construction with the
reuse weight fixed at zero in the first flow and in the passes of the other pictures (no search):
the control that separates the reuse penalty from "several pictures per caption". ``argmax`` is
SynC's own procedure (independent best candidate of every caption, SynC's retention, one picture per
caption) run on the same pool; it is the control that separates the pool from the pairing.
``one_image`` is the method's construction with every pair of a caption replaced by the caption's
best pair (``passes.one_image_pairs``): the number of pairs, the captions and how often each caption
is trained on are those of the method, and every caption sees one picture. It is the control that
separates the variety of pictures of a caption from how often the caption is sampled.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

Construction = Literal["multi_image", "multi_image_no_reuse", "argmax", "one_image"]
CONSTRUCTIONS = get_args(Construction)
MULTI_IMAGE: Final[Construction] = "multi_image"
MULTI_IMAGE_NO_REUSE: Final[Construction] = "multi_image_no_reuse"
ARGMAX: Final[Construction] = "argmax"
ONE_IMAGE: Final[Construction] = "one_image"
# The constructions made of a first flow, SynC's retention, own pictures and other pictures.
FLOW_CONSTRUCTIONS: Final = (MULTI_IMAGE, MULTI_IMAGE_NO_REUSE, ONE_IMAGE)
# The reuse weight of ``multi_image_no_reuse``. At zero a flow has no price for using a picture
# again, so every caption takes its best allowed candidate (the rank tie-break decides equal
# scores).
NO_REUSE_WEIGHT: Final = 0.0

# Pictures of other captions per kept caption, one flow each (``passes.other_pairs``). Three is the
# method's setting, chosen on COCO and Flickr30k validation together with the rule below: giving
# every caption more other pictures moves the two validation sets in opposite directions. A recipe
# may ask for fewer (``PairingRecipe.other_pictures``): the passes run in order and none reads a
# later one, so its pairs are the method's pairs without those of the passes left out.
NUM_OTHER_PICTURES: Final = 3
# Passes of the other pictures a kept caption without an own pair takes part in: the first only.
# Only a caption that has an own picture, and so a picture that fits its text for certain, also
# receives the later pictures of other captions; the rule keeps the share of the pairs whose
# picture belongs to another caption from outgrowing the share that fits.
PASSES_WITHOUT_OWN_PAIR: Final = 1
