"""The data dictionary of the picks and the pictures of the example figures: ``examples.csv`` and
the files below ``figures/`` that carry pictures (JPEG crops and the LaTeX fragments that lay them
out). The file names are the ones of ``figures_pictures`` (placeholders in angle brackets stand for
a number or a picture kind)."""

from __future__ import annotations

from .examples_table import COLUMNS

CROP_OUTPUTS = (
    "fig_teaser",
    "fig_qual_captions",
    "fig_qual_selected",
    "fig_qual_pairs",
    "fig_qual_multi",
    "fig_s_pairs_sources",
)
FILES = {
    "examples.csv": "the picks of the example figures: one row per picture, caption, reference "
    "or prediction a figure shows, drawn by the rules of examples.json from the records (the "
    "figures and the teaser macros read this table)",
    "figures/tz_own_<kind>.jpg": "teaser and framework crops: the caption's own pictures (its "
    "pool picture, kind SD, and its render), 384 px square (0.75 in, 512 dpi)",
    "figures/tz_rel<j>_<kind>.jpg": "teaser and framework crops: the pictures of other captions "
    "the main arm pairs the caption with, j = 1, 2, ... in the order of their rank",
    "figures/tz_sync_<kind>.jpg": "teaser crop: the picture SynC pairs the caption with",
    "figures/tz_reused_<kind>.jpg": "teaser crop: SynC's most reused picture",
    "figures/fig_qual_captions.tex": "LaTeX layout of the random caption figure: test images with "
    "the reference and the caption of every arm, unsupported words in red",
    "figures/fig_qual_selected.tex": "LaTeX layout of the selected test images (registered by "
    "image id): a panel letter (and Failure case for a failure), the reference and the caption "
    "of every arm, as the random caption figure",
    "figures/fig_qual_pairs.tex": "LaTeX layout of the re-rendered captions: pool picture and "
    "render side by side with their SigLIP2 cosines",
    "examples_sources.csv": "the picks of the supplement's figure of training pairs: the rule "
    "qualitative_training_pairs_sources of examples.json drawn in each caption source it names, "
    "in the columns of examples.csv (source names the caption source)",
    "figures/fig_s_pairs_sources.tex": "LaTeX layout of the supplement's training pairs, the full "
    "text width (7.16 in): one row per caption source with its name at the left and two "
    "captions side by side, each caption in italics and its pictures under it on slots of "
    "0.48 in, an own picture in a green frame and a related one in a grey frame, the generator "
    "under each",
    "figures/qual_spair<k>_<j>.jpg": "the j-th picture the main arm pairs the k-th caption of the "
    "supplement's figure with (own pictures first), 288 px square (0.48 in, 600 dpi)",
    "figures/fig_qual_multi.tex": "LaTeX layout of the training pairs, one column wide, on a grid "
    "of four picture slots (0.83 in each): each caption in italics, then its pictures left-aligned "
    "under it with the generator under each, an own picture in a green frame and a related one in "
    "a grey frame; two consecutive captions of at most two pictures share a row",
    **{
        f"figures/crops_{name}.csv": "the picture crops of the output: file, the pixels of the "
        "source crop (source_px), the pixels written (written_px), the printed width in inches "
        "and the dpi they give (at least 320), and whether the source was resampled up "
        "(Lanczos) to reach the width"
        for name in CROP_OUTPUTS
    },
    "figures/qual_test<k>.jpg": "the k-th test image of the random caption figure, 4:3, 540 px "
    "wide (1.66 in, 325 dpi)",
    "figures/qual_sel<k>.jpg": "the k-th selected test image, 4:3, 540 px wide",
    "figures/qual_pair<k>_<kind>.jpg": "the pool picture (kind SD) and the render of the k-th "
    "re-rendered caption, 288 px square (0.87 in, 331 dpi)",
    "figures/qual_multi<k>_<j>.jpg": "the j-th picture the main arm pairs the k-th caption with "
    "(own pictures first), 288 px square (0.83 in, 347 dpi)",
}
EXAMPLE_COLUMNS = {
    "figure": "the figure of examples.json (teaser, qualitative_captions, "
    "qualitative_selected, qualitative_training_pairs, qualitative_training_pairs_sources, "
    "qualitative_rerendered)",
    "example": "the number of the example within the figure, from 0",
    "slot": "what the row is within the example: caption, image, reference, an arm id "
    "(its prediction), own_sd, own_render, related<j>, sync, reused, reused_caption<j>, "
    "picture<j>, sd, render",
    "role": "picture, caption, reference, or prediction",
    "source": "the caption source whose records a row of a training-pairs figure is drawn "
    "from (empty for the other figures)",
    "caption_row": "the training caption (row of 01_prepare/tables/captions.jsonl)",
    "image_id": "the benchmark image of a caption figure's example",
    "test_index": "the position of that image in the benchmark split's image table",
    "text": "the caption, reference or prediction",
    "arm": "the arm whose caption a prediction is",
    "fit_seed": "the training seed of the fit whose chosen window gave the prediction",
    "marked_words": "the words of a prediction that name an object the CHAIR record calls "
    "hallucinated (chair__hallucinated of the reading), ';'-joined",
    "marked_spans": "the same words as character spans 'start-end' of the text, ';'-joined",
    "picture_kind": "SD (a picture of the pool), FLUX (a render) or test (a benchmark image)",
    "picture_file, picture_sha256": "the picture file (path from the project root) and its "
    "SHA-256, checked against the stage record that names it",
    "relation": "how a picture belongs to the caption: own, related (a picture of another "
    "caption in the main arm's pairs), sync (the picture SynC pairs it with), reused (SynC's "
    "most reused picture), test",
    "outcome": "win or failure: how a named test image of the selected figure is shown "
    "(empty for the other figures)",
    "cider_margin": "on the image row of a named test image whose figure registers one: the "
    "CIDEr margin (x100) of the rule, which the per-image CIDEr of the main arm exceeds SynC's "
    "by (win) or falls short of it by (failure) in every seed, checked here",
    "cider_differences": "on the same row: the per-image CIDEr (x100) of the main arm minus "
    "SynC's at the chosen window of every seed, in seed order, one decimal, ';'-joined",
    "paired": "1 when the main arm's pairs hold the picture for the caption, else 0",
    "rank": "the picture's rank among the caption's Top-15 candidates",
    "image_row": "the union image row of the arm's pairs (below the pool size: the pool "
    "picture of that caption row; above: the render at that position of renders.npz)",
    "siglip2": "the SigLIP2 cosine of the picture to the caption: fit_sd or fit_render of "
    "render_gain.npz of the arm that renders every caption, at the caption's row",
    "uses": "the number of captions SynC pairs the picture with",
    "other_captions": "of them, the captions the teaser does not show",
}
SECTIONS = {"examples.csv": EXAMPLE_COLUMNS, "examples_sources.csv": EXAMPLE_COLUMNS}
CROP_COLUMNS = {
    "file": "the picture file written below the output directory",
    "source_px, written_px": "the width in pixels of the source crop and of the file",
    "printed_in, dpi": "the width in inches the paper prints the picture at and written_px over it",
    "upsampled": "True when source_px < written_px: the crop was resampled up",
}
assert {name for key in SECTIONS["examples.csv"] for name in key.split(", ")} == set(COLUMNS)
