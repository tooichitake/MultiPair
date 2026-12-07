# The report: the tables, figures and numbers of the paper

`python -m caption_curation.report` reads the native records of the run trees (`runs/<study_id>/<run>/`,
written by the seven stages) and a small inputs folder, and writes every table, figure and number of
the paper into one output directory. It filters, takes means over seeds and differences of means,
counts shares, sorts and formats; it selects nothing (the checkpoint of every fit was chosen by
stage 06) and has no confidence interval, p-value or decision label. `report/read.py` is the only
module that opens a run record, one `Kind` per record file with the stage and the runner command
that writes it. `report/data_dictionary.json` (written with the outputs) describes every file and
column; `manifest.json` names the SHA-256 of every input read and every file written.

## The two modes

```
# formal: the profiles of the protocol records in force; every output is required
python -m caption_curation.report --protocol protocols/r22-protocol.json \
    --protocol protocols/r22-protocol-controls.json \
    --inputs INPUTS --out runs/paper-l6-r22/report

# smoke: smoke profiles only (`[experiment] smoke = true`); builds what they can serve
python -m caption_curation.report --smoke --profile configs/coco-smoke.toml [--profile ...] \
    --inputs <dir> --out <dir>
```

A formal report re-resolves every profile against the protocol record that lists it and stops on a
profile that changed, on a record file (fit, evaluation) written under another `protocol_sha256`
than the record that lists its profile and arm, on an input whose SHA-256 differs from
the report already in `--out` (`manifest.json`), and on any output whose needs (profile, captioner,
arms, benchmarks, metrics, extended metrics) the study lacks. A smoke report builds the outputs
whose needs are met and lists the others in `manifest.json` under `not_built` (outputs: what the
study lacks; macros: why one was left out). Nothing is written before every output is built.

The records of one study are given by repeating `--protocol` (all of one `study_id`; the manifest
names each with its SHA-256). Every profile is checked against the record that lists it. Two profiles
of one run tree that train one captioner (`coco.toml` and `coco-controls.toml`) become one view of
that captioner whose arms are the union of theirs; their arms must be disjoint (an overlap, or
other seeds, windows or benchmarks, is an error that names the profile), and each arm keeps its
profile file and its record, which is what its fits are checked against and what the repair
commands name. The study of the paper needs the arms of every record, so a formal report with the
main record alone stops, naming the arm, at the first check that needs a control arm.

## The inputs folder

| file | what it holds |
|---|---|
| `literature.csv` | the published numbers of other methods (table, group, label, cite key, venue, setting, metric, value, the table and page they stand on and a note; the note `ViT-L/14` documents a row measured with the larger image encoder; the result tables print no published row of the baseline or of SynC, `tab_reproduction` reads them; a published row is never indented: a method on top of another captioner is no row of ours); a number is a row, no row twice |
| `history.csv` | numbers an earlier revision measured and this one does not redo (a key of letters, which is its macro name, a value, a unit, the record it came from and that record's SHA-256, checked at every build) |
| `examples.json` | the picks of the example figures: a reason per figure and a rule (seed, count, filters) or ids with a reason and filters, the named test images optionally with the CIDEr margin they meet in every seed (`cider_margin`, CIDEr x100) (schema `examples-v1`; validated here, drawn by the example figures) |

The `inputs` output is the one reader of the folder; its tables `literature` and `history` are held
in memory (the manifest names the files) and read by the tables of the paper and by the macros.

## The outputs

Paths are below `runs/<study_id>/<run>/` (`<c>` the captioner, `<arm>` the registry id).

| file | records read | what it shows |
|---|---|---|
| `results_long.csv` | `06_evaluation/<c>/<arm>/{summary.json, readings.csv}` | every metric of every domain at the chosen windows, per seed and `mean` |
| `windows_long.csv` | `06_evaluation/<c>/<arm>/windows.csv`, `05_training/<c>/<arm>/summary.json` | the CIDEr of every window of every fit, with the window length of the budget |
| `checkpoint_choice.csv` | `06_evaluation/<c>/<arm>/selection.csv` | the window each fit chose on each benchmark |
| `diversity.csv`, `objects.csv` | `.../seed_<s>/<benchmark>/extended.json` | the diversity and the object recall and hallucination of the captions, per seed and `mean` |
| `spice_parts.csv` | `.../seed_<s>/<benchmark>/scores/per_image.npz` | the mean over the test images of the per-image SPICE precision, recall and F of each category (All, Object, Attribute, Relation, Color, Cardinality, Size) of every fit, per seed and `mean`, x100; the F of All is checked against the reading's SPICE |
| `render_use.csv` | `01_prepare/tables/captions.jsonl`, `02_features_assignment/methods/<arm>/pairs.npz`, `04_pairing/<arm>/{summary.json, pairs.npz, renders.npz}` | per arm: the share of the main arm's poorly matched captions it retains, the retained captions that have an own image (a picture drawn from them) and their words, the re-rendered images paired with the caption they were drawn from, and, among the captions SynC and the arm both retain and the arm pairs with two or more images, the share whose SynC image is one of them |
| `image_groups.csv` | `.../scores/{corpus.json, per_image.npz}`, `extended_per_image.npz`, `01_prepare/benchmarks/<b>/<split>/images.jsonl` | the main arm minus SynC by group of test images (reference-length terciles, rarity bins) |
| `benchmarks.csv` | `01_prepare/summary.json` | the images of every benchmark and NoCaps subset |
| `pairs.csv`, `image_use.csv`, `exposure.csv` | `02_features_assignment/metrics/`, `02_features_assignment/methods/<arm>/pairs.npz`, `04_pairing/<arm>/{summary.json, identity.json, pairs.npz, metrics/}` | the training pairs of every arm: counts, reuse, the mean round-trip score, the use of pictures, pictures per caption |
| `view_similarity.csv` | `04_pairing/<main arm>/{pairs.npz, renders.npz}`, the SigLIP2 image vectors and the sentence vectors of `02_features_assignment/features/`, the image vectors of `04_pairing/<main arm>/features/` and of the redraw arm | in every source, the mean cosine between the images the main arm pairs with one caption (an own image and a re-render, an own and a related image also by the generators of the two, two related images), between the pool picture and the render of every re-rendered caption, between the pool picture and the Stable Diffusion v1.4 redraw of a caption (COCO) and between two unrelated images of its pool, and between a caption and the caption each of its related images was drawn from and between random captions; the vectors are read through memory maps in blocks, and the manifest names the SHA-256 of the stores' `index.json` |
| `same_photo.csv` | `01_prepare/benchmarks/<b>/test/metadata.json` and the Karpathy release it names (checked by its SHA-256), `01_prepare/tables/captions.jsonl`, `04_pairing/<main arm>/{pairs.npz, renders.npz}`, the sentence vectors of `02_features_assignment/features/` | in the sources whose captions were written for photographs (COCO, Flickr30k): the captions matched to a photograph of the release's training splits, the share of a sample of the main arm's related pairs whose two captions describe one photograph, and the similarity of the first two captions of a photograph |
| `related_flows.csv` | `04_pairing/<arm>/pairs.npz` of the main arm and of the two related-image controls | the main arm's related pairs by the flow that placed them (the first control that holds a pair) with their mean round-trip score |
| `selection.csv`, `orderings.csv`, `gain_hist.csv`, `gain_means.csv` | `03_selection/summary.json`, `04_pairing/<arm>/{summary.json, metrics/selection_analysis.json, gain_hist.csv}` | the gain of the renders by group, the selection analysis of the arm that renders every caption (checked against the main arm's render set and order), the histogram of the gain and the mean gain of the selected and of the not selected captions (from the counts of the two arms' summaries) |
| `judge_controls.csv` | `07_audit/<main arm>/panel.json`, `07_audit/judge/records/part-<n>.jsonl`, `01_prepare/tables/images.jsonl`, `04_pairing/<arm>/{pairs.npz, renders.npz, summary.json}` | the Q-Judger rating of the COCO audit sample's captions under the pairs of the main arm and of the control with one image per caption |
| `audit.csv`, `audit_paired.csv` | `07_audit/<arm>/judge.json` | the audit means by stratum and the paired differences |
| `cost.csv` | the receipts and invocation logs of every stage, `job.json`, `front_end.json`, `summary.json` | seconds, bytes written, device, renders drawn and the retrieval of the front end, per stage; a record, no macro reads it |
| `hyperparameters.csv` | the resolved profile files, the main arm's budget, pairing and training records (the class counts of the entity vocabularies of `05_training/<c>/<arm>/summary.json`) | every setting of the study with where it comes from |
| `numbers.csv`, `macros.tex` | the tables above, `literature`, `history` | the numbers of the running text (below) |
| `tables/tab_*.tex` | the tidy tables (`data_dictionary.json`, section named after the file) | one `tabular` per table of the paper and the supplement, without a float: the wrapper and the caption are the paper's; the components (`tab_components`), the design choices (`tab_design`), the four caption sources (`tab_pairs_sources`), the derived settings (`tab_s_derived`), the reproduction of the published baselines (`tab_reproduction`), the content of the generated captions (`tab_content`), the related images (`tab_related`), the second captioner in one column (`tab_viecap`: CIDEr and SPICE) and with five metrics (`tab_s_viecap`) and the statistics of the gain predictor by group (`tab_s_features`) are among them; the CIDEr of every table has one decimal, shares are plain numbers with `(%)` in the header, and the rows of the COCO-trained models carry one block of names in one order in every table that lists them (`table_arms.block_label`) |
| `figures/fig_analysis.pdf` | `pairs`, `results_long` | the analysis figure, three panels in one row: (a-c) the COCO, Flickr30k and NoCaps CIDEr against the mean images per caption of the arm's pairs (one line through SynC's argmax on the extended pool, the two related-image controls and the main arm, each at its own x, SynC's points as squares and the main arm as a star, the direct labels SynC and MultiPair in panel (a); the control arm with one image per caption as one open circle) |
| `figures/fig_gain.pdf` | `gain_hist`, `gain_means`, `selection` | the gain figure: the density of the gain of a re-rendered image for the selected captions and for the captions not selected, in the same bins, a dashed line at each set's mean (the means are in the key), one panel one column wide |

| `examples.csv` | stage-01 tables, chosen-window predictions, `extended_lists.jsonl`, `scores/{corpus.json, per_image.npz}`, `pairs.npz`, `renders.npz`, `render_gain.npz` | the picks of `examples.json` as data: caption, reference, pictures, SigLIP2 values, marked words, and for the named test images the registered CIDEr margin (`cider_margin` of the figure's filters), which the per-image CIDEr of the main arm minus SynC's meets in every seed (checked; a pick that misses it stops the report) |
| `figures/fig_teaser.tex`, `figures/tz_*.jpg` | `examples.csv` and the pictures | the crops of the teaser and framework figures |
| `figures/fig_qual_captions.tex`, `figures/fig_qual_selected.tex`, `figures/qual_test<k>.jpg`, `figures/qual_sel<k>.jpg` | `examples.csv` and the test pictures | the random test images (twelve, one fragment) and the selected test images (registered by image id, each with the word that picks its reference and whether it is the failure case; the fragment prints the panel letter and Failure case; an unsupported word is red with a rule at a fixed depth under it, the macro `\unsupported` defined at the head of the fragment, no package), each with the captions of SynC and the main arm |
| `figures/fig_qual_pairs.tex`, `figures/fig_qual_multi.tex`, `figures/qual_pair<k>_<kind>.jpg`, `figures/qual_multi<k>_<j>.jpg` | `examples.csv` and the pictures | the re-rendered captions with their pool and render pictures, and the pictures the main arm pairs with a caption |
| `examples_sources.csv` | the same records as `examples.csv` for each of the four caption sources (the main arm's stage-01 tables, `pairs.npz` and `renders.npz`) | the random training pairs of the main arm in every caption source (figure `qualitative_training_pairs_sources` of `examples.json`), with the columns of `examples.csv` and its `source` |
| `figures/fig_s_pairs_sources.tex`, `figures/qual_spair<k>_<j>.jpg` | `examples_sources.csv` and the pictures | the supplement's training pairs: one row per caption source, two captions each with the own picture (green frame) and the related pictures, labelled SD or FLUX |
| `figures/crops_fig_teaser.csv`, `figures/crops_fig_qual_captions.csv`, `figures/crops_fig_qual_selected.csv`, `figures/crops_fig_qual_pairs.csv`, `figures/crops_fig_qual_multi.csv`, `figures/crops_fig_s_pairs_sources.csv` | the pictures of `examples.csv` | per output, one row per JPEG crop: the pixels of the source crop and of the file, the printed width and the dpi they give (at least 320), and whether the source was resampled up |

The picture files and fragments that `examples.csv` feeds, by name: `figures/tz_own_<kind>.jpg`, `figures/tz_rel<j>_<kind>.jpg`, `figures/tz_reused_<kind>.jpg`, `figures/tz_sync_<kind>.jpg`.

The tables of the paper and the figures read the tidy tables only; a table or figure that lacks a
row it prints or draws stops a formal report with an error that names it. Figures are vector PDFs in
the project style (`viz/style.py`): Times (TeX Gyre Termes, the body font of the IEEE Transactions template, read from
the TeX Live installation, `viz/fonts.py`) at 8 pt, embedded in the file, no title, panel
letters, the keys below the panels.

## The paper's layout

`paper_layout.py` names what the paper is about: the three arms of the comparison and the arms of the
component and design tables, the caption sources, the test sets and the (source, test)
settings. Every table, figure and macro module takes them from there.

## The macros

`macros.tex` has one `\newcommand{\name}{printed\xspace}` per number of the running text.
`numbers.csv` has one row for each, with the columns `macro, value, printed, kind, source_file,
source_field, derivation, input_sha256`. The kinds: `record` (a cell of a table above, passed
through), `input` (a number of `literature.csv`), `history` (a number of `history.csv`) and `derived`
(a registered function of cells: `value, difference, total, share, ratio, complement, smallest,
largest, smallest_of, largest_of, distinct, points_over, points_under, long_sample_share,
views_per_caption`). A difference (`difference`, `points_over`, `points_under`) is taken
between the two values as the macro's format prints them, so subtracting the printed numbers of two
table cells gives the printed difference. Counts follow the IEEE style: an integer part of five
or more digits is grouped in threes by a thin space (`61\,008`), one of four digits is not (`5000`);
the same rule holds in every table. A macro
without a source, two macros with one name or a `\newcommand` without a row is an error; a formal
report stops at a macro it cannot resolve, a smoke report leaves it out and says why.

## When a record is missing

Every error is a typed `ReportError` with a `Repair:` line (also `ChangedFileError`, `MissingPictureError`): `MissingRecordError` names the stage and
the runner command that writes the record, `StageNotCompleteError` (the stage's receipt does not
say `complete`), `MissingInputError` the file of the inputs folder,
`MissingArmError` what the study lacks for an output (a formal report: for the paper's study), `WrongProtocolError`, `ProfileChangedError`,
`ChangedInputError` (the inputs a report in `--out` was built from changed: restore them or move the
old `manifest.json` away), `MismatchedSelectionError` (the analysis measured another render set),
`MissingStratumError`, `MissingCellError` (a table of ours lacks a number), `MissingFigureDataError`
(a figure lacks a row), `BadInputError` and `MacroError`. The report never skips a record.

## On a tiny project

`tests/integration/test_report.py` builds the tiny project (`tests/integration/tiny_project.py`: 64
captions, synthetic images, fake encoders and judge), runs the stages of four PCM-Net arms and three
ViECap arms in one run tree and then the report in smoke mode with both profiles
(`--smoke --profile configs/tiny.toml --profile configs/tiny-viecap.toml`, the inputs folder made by
`tests/fakes/report_inputs.py` from the macros' own cells):

```
pytest tests/integration/test_report.py --basetemp=<dir>
```

`<dir>/clone<N>/report` holds the report; its `manifest.json` lists the outputs the tiny project
cannot serve (one source, four arms, two metrics). The unit tests (`tests/unit/report/`) run every
output on a synthetic study of all four sources and both captioners (`tests/fakes/report_tree/`, one
module per stage; its directories come from the registry and `stages.layout`).
