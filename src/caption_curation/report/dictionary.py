"""The data dictionary of the report's output directory (``data_dictionary.json``): what every file
and column means, in the form of the stage dictionaries (``scope``, ``files``, one section per
file). The test that runs the report on the tiny project checks the written tree against it."""

from __future__ import annotations

from .dictionary_outputs import FIGURES, INPUTS, READS
from .dictionary_pictures import CROP_COLUMNS, CROP_OUTPUTS
from .dictionary_pictures import FILES as PICTURE_FILES
from .dictionary_pictures import SECTIONS as PICTURE_SECTIONS
from .dictionary_tables import TABLES, TEX_TABLES

FILE = "data_dictionary.json"

REPORT_DICTIONARY = {
    "scope": "Every table, figure and number of the paper, read from the native records of the "
    "run trees (runs/<study_id>/<run>/) and the inputs folder by filtering, averaging over seeds, "
    "subtracting, counting shares, sorting and formatting only (python -m "
    "caption_curation.report). The tidy tables are the data of the paper's tables and figures; "
    "the values keep the scale of the record they come from (CIDEr about 1 for a reading, 0-100 "
    "for the Q-Judger score, shares 0-1) unless a column says otherwise. 'profile' is the source "
    "(coco, flickr30k, cc3m, ss1m) and 'captioner' the captioner of the fits (pcmnet, viecap); "
    "'seed' is a training seed or 'mean', the mean over the seeds of the per-seed values. There "
    "is no confidence interval, p-value or decision label in any file. A table or figure has a "
    "section named after its file that lists, by tidy table or input, the columns it reads; "
    "'inputs' describes the files of the inputs folder.",
    "files": {
        "manifest.json": "what the report was built from and what it wrote: the SHA-256 of every "
        "record and input file read (in total and by output), of every file written, the code "
        "identity, the protocol records and the date (the one field that differs between two "
        "builds of the same inputs); not_built lists the outputs a smoke report could not build "
        "and the macros it left out",
        **{f"{name}.csv": table["file"] for name, table in TABLES.items()},
        **{f"tables/{name}.tex": text for name, text in TEX_TABLES.items()},
        **{f"figures/{name}.pdf": text for name, text in FIGURES.items()},
        **PICTURE_FILES,
        "macros.tex": "one \\newcommand per number of the running text: the printed value "
        "(CIDEr x100, shares with their percent sign, a minus as \\ensuremath{-}) followed by "
        "\\xspace; every macro has a row in numbers.csv",
    },
    "manifest.json": {
        "schema, date": "the manifest schema and the UTC time the report was built",
        "study_id, mode": "the study (runs/<study_id>) and 'formal' (protocol records) or 'smoke'",
        "protocols": "the protocol records the report was built under (path from the project "
        "root and SHA-256 of each; empty for a smoke report)",
        "code": "the code identity (source_identity): git head, whether tracked files differ, "
        "the hash of the package sources",
        "profiles": "by profile: the source, the run tree and, by captioner, the first profile "
        "file, the arms and for every arm the profile file that trains it and the SHA-256 of the "
        "protocol record that lists it (null in smoke mode)",
        "inputs": "every file read, by path from the project root (or absolute outside it), with "
        "its SHA-256",
        "outputs": "by output: files (written, with their SHA-256) and inputs (the files its "
        "builder read, with their SHA-256)",
        "not_built": "outputs (by name: what the study lacks) and macros (by name: why it was left "
        "out); empty in a formal report",
    },
    **{f"{name}.csv": table["columns"] for name, table in TABLES.items()},
    **READS,
    "inputs": INPUTS,
    **PICTURE_SECTIONS,
    **{f"figures/crops_{name}.csv": CROP_COLUMNS for name in CROP_OUTPUTS},
}
