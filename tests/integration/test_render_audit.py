"""Stage 07 for the main render arm on the tiny project, after the real stages 03 and 04.

The audit reads the file the pairing stage really writes (``04_pairing/<arm>/renders.npz``), not a
fabricated one: the main arm runs its whole chain (selection, pairing, training, evaluation) and
the audit of the source follows the arms, rating the ``sample`` stratum of all its pairs and the
``render`` stratum of the pairs whose picture is a render with the same judge, next to SynC's pairs
of the same captions (stage 02). The blind export is checked as a rater would see it.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np
import pytest

from caption_curation.data.pairs import RENDER, Pairs
from caption_curation.utils.io import read_json, read_records
from integration import tiny_project
from integration.render_project import MAIN, PROFILE, RENDERS
from integration.tiny_project import CONFIG, Tiny

pytestmark = [
    pytest.mark.slow,
    pytest.mark.usefixtures("arms_fit_the_tiny_project", "render_fakes"),
]
SYNC = "sync"


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The render-arm project with the main arm audited and exported to raters as well."""
    root = tiny_project.build(tmp_path_factory.mktemp("clone"))
    path = root / CONFIG
    text = path.read_text(encoding="utf-8")
    for key, listed in (("methods", '["sync", "pcmnet"]'), ("arms", '["sync"]')):
        assert f"{key} = {listed}\n" in text
        text = text.replace(f"{key} = {listed}\n", f'{key} = {listed[:-1]}, "{MAIN}"]\n')
    path.write_text(text + PROFILE, encoding="utf-8")
    return root


@pytest.mark.incremental
class TestRenderArmAudit:
    def test_the_arms_run_their_chains_and_the_audit_follows_the_last(self, tiny: Tiny) -> None:
        tiny.run("--method", SYNC, "--method", MAIN)
        for notebook, method in (
            ("05_training", SYNC),
            ("04_pairing", MAIN),
            ("05_training", MAIN),
            ("06_evaluation", MAIN),
            ("07_audit", None),
        ):
            assert tiny.receipt(notebook, method)["status"] == "complete", (notebook, method)

    def test_the_audit_reads_the_renders_file_the_pairing_stage_wrote(self, tiny: Tiny) -> None:
        pairing = tiny.stage("04_pairing", MAIN)
        listed = np.load(pairing / "renders.npz")
        pairs = Pairs.load(pairing / "pairs.npz")
        pool = tiny_project.TRAIN
        assert listed["image_row"].tolist() == list(range(pool, pool + RENDERS))
        assert set(pairs.image_row[pairs.origin == RENDER].tolist()) <= set(listed["image_row"])

    def test_the_render_stratum_is_rated_next_to_the_stratum_of_all_pairs(self, tiny: Tiny) -> None:
        audit = tiny.stage("07_audit", MAIN)
        summary = read_json(audit / "summary.json")
        strata = summary["judge"]["strata"]
        assert {"sample", "own", "other", "render"} <= set(strata)
        render, sample = strata["render"][MAIN], strata["sample"][MAIN]
        assert render["pairs"] == render["render_pairs"] > 0 and render["invalid"] == 0
        assert sample["render_pairs"] > 0  # the all-pairs stratum holds renders too
        assert strata["render"][SYNC]["render_pairs"] == 0  # SynC's pairs of the same captions
        panel = read_json(audit / "panel.json")
        assert panel["render"]["arm_pairs"] == render["pairs"]
        # one rating record per distinct pair of the source, the same judge for every stratum
        records = list(read_records(tiny.stage("07_audit") / "judge/records"))
        assert all(r["parsed"]["status"] == "rated" for r in records)
        assert len({r["key"] for r in records}) == len(records)
        diversity = read_json(audit / "diversity.json")["arm"]
        assert diversity["unique_render_pictures"] > 0 and diversity["render_pair_share"] > 0

    def test_a_rater_receives_nothing_that_marks_the_arm_a_role_or_a_render(
        self, tiny: Tiny
    ) -> None:
        audit = tiny.stage("07_audit", MAIN)
        panel = audit / "human"
        assert sorted(path.name for path in panel.iterdir()) == ["images", "panel.csv"]
        key = read_json(audit / "key/key.json")["items"]
        assert any(item["is_render"] for item in key) and any(not i["is_render"] for i in key)
        text = (panel / "panel.csv").read_text()
        words = set(re.findall(r"[a-z0-9_]+", text.lower()))  # whole words: "brown" is no "own"
        assert not words & {MAIN, SYNC, "render", "renders", "flux4b", "role", "own", "other"}
        assert not any(name in text for name in (MAIN, SYNC, "flux4b", "render"))
        with (panel / "panel.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(key) and {r["image"].split("/")[0] for r in rows} == {"images"}
        # one modification time for everything, whatever the age of the source pictures
        files = [path for path in panel.rglob("*") if path.is_file()]
        assert len({os.stat(path).st_mtime for path in files}) == 1
        assert all(
            (path.suffix in (".jpg", ".csv") and path.stem.isdigit()) or path.suffix == ".csv"
            for path in files
        )

    def test_an_audit_run_again_changes_nothing_and_never_touches_a_filled_panel(
        self, tiny: Tiny
    ) -> None:
        audit = tiny.stage("07_audit", MAIN)
        csv_path = audit / "human/panel.csv"
        filled = csv_path.read_text().replace(",,", ",4,", 1)
        csv_path.write_text(filled)
        judged = (tiny.stage("07_audit") / "judge/records").stat().st_mtime_ns
        tiny.run("--stage", "audit", "--resume")
        assert csv_path.read_text() == filled
        assert (tiny.stage("07_audit") / "judge/records").stat().st_mtime_ns == judged
