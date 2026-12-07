"""What a formal report requires of its study: the paper's whole study.

The outputs of the manifest name what each needs, and a formal report builds every output. Some
outputs are generic over the profiles a study has (the tidy tables, the audit), so a protocol
record that lacks a profile, a captioner or an audited arm would still build them, with whole
sources missing from every table. A formal report therefore checks the study itself first: the four
caption sources with the three arms of the paper's results trained and audited, the nine arms of
the ablation on COCO, and every registered captioner on COCO. A smoke report skips the check.
"""

from __future__ import annotations

from ..registry import CAPTIONER_NAMES
from .errors import MissingArmError
from .paper_layout import COCO, CORE, MAIN_CAPTIONER, PAPER_SOURCES
from .study import Need, Study
from .table_arms import trained_arms

PAPER_NEEDS = (
    *(Need(source, MAIN_CAPTIONER, CORE, audited=CORE) for source in PAPER_SOURCES),
    Need(COCO, MAIN_CAPTIONER, trained_arms()),
    *(Need(COCO, captioner, CORE) for captioner in CAPTIONER_NAMES),
)


def require_paper_study(study: Study) -> None:
    """A formal study is the paper's study: stop, naming what is missing, when it is not."""
    unmet = study.unmet(PAPER_NEEDS)
    if unmet:
        raise MissingArmError("the study of the paper", unmet)
