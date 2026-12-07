"""Golden test of the macros: the numbers the paper prints, against values computed by hand.

The synthetic study of ``fakes/report_tree`` makes the same CIDEr difference in every cell, so a
macro that reads the wrong cell or has its subject and control swapped would still print the right
number. This module writes a study of its own whose CIDEr of a cell is a closed formula with an
interaction (``mean_cider``: the arm's level times a factor of the source, the captioner and the
test set), so every cell has its own value and every difference its own sign and size. The
expected values are literals worked out from that formula and from the round numbers of the
synthetic records (pairs, exposure, receipts), or are recomputed from the raw record files by plain
numpy and csv code that shares nothing with the report.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.registry import MAIN_METHOD
from caption_curation.report.build import build_report
from caption_curation.report.errors import BadInputError
from caption_curation.report.macros import MACROS
from caption_curation.report.read import Records
from fakes.report_inputs import write_inputs
from fakes.report_tree import TreeWriter, paper_spec

MAIN, SYNC = MAIN_METHOD, "sync"
LEVEL = {
    "pcmnet": 0,
    "sync": 4,
    "repair_no_render": 6,
    "repair_argmax": 5,
    "repair_no_reuse": 9,
    MAIN: 10,
    "repair_random": 8,
    "repair_all": 11,
    "repair_sd14": 7,
    "repair_related1": 7,
    "repair_related2": 9,
    "repair_one_image": 3,
}
SOURCE = {"coco": 0, "flickr30k": 1, "cc3m": 2, "ss1m": 3}
DOMAIN = {"coco": 0, "flickr30k": 1, "nocaps": 2, "nocaps-in": 3, "nocaps-near": 4, "nocaps-out": 5}
CAPTIONER = {"pcmnet": 0, "viecap": 1}
SEED_OFFSET = {1234: -0.001, 1235: 0.0, 1236: 0.001}  # sums to zero: the mean is the cell's value
AUDIT_ARM = {"pcmnet": 64.0, "sync": 70.0, MAIN: 66.0}
AUDIT_STRATUM = {
    "sample": 0.0,
    "own": 3.0,
    "other": -2.0,
    "render": 1.0,
    "render_own": 4.5,
    "render_other": -3.0,
}


def mean_cider(source: str, captioner: str, arm: str, domain: str) -> float:
    """The mean over the seeds of a cell, native scale: 1 + 0.0002 x level x (1 + 3 source + 7
    domain + 2 captioner), so the difference of two arms is 0.02 x their levels' difference x the
    cell's factor, in points."""
    factor = 1 + 3 * SOURCE[source] + 7 * DOMAIN[domain] + 2 * CAPTIONER[captioner]
    return 1.0 + 0.0002 * LEVEL[arm] * factor


def points(subject: tuple, control: tuple) -> float:
    """CIDEr x100 of the subject cell minus the control cell."""
    return 100 * (mean_cider(*subject) - mean_cider(*control))


# What the curves of the study add to the cell's value (native scale): the first captioner's best
# window is its last, the second's the one before it and its last window falls by ``DROP`` of the
# arm; the main arm starts ``DIP`` low on NoCaps; SynC's seed 1235 is above the main arm's on
# Flickr30k-to-COCO (its seeds still average to the cell's value).
DROP = {"pcmnet": 0.030, "sync": 0.0217, MAIN: 0.0041}
DIP = 0.0175
LOSS_CELL = ("flickr30k", "pcmnet", SYNC, "coco")
LOSS_SHIFT = {1234: -0.003, 1235: 0.006, 1236: -0.003}


class GoldenTree(TreeWriter):
    """The synthetic tree with the CIDEr of ``mean_cider`` at each fit's best window (see ``DROP``,
    ``DIP``) and the judge means of ``AUDIT_ARM`` / ``AUDIT_STRATUM``, with a ``reward`` next to
    ``overall`` as the real judge file has."""

    def cider(self, source, arm, captioner, domain, seed, w):
        value = mean_cider(source, captioner, arm, domain) + SEED_OFFSET[seed]
        if (source, captioner, arm, domain) == LOSS_CELL:
            value += LOSS_SHIFT[seed]
        last = self.spec[source].windows - 1
        peak = last - 1 if captioner == "viecap" else last
        if w <= peak:
            value -= 0.0005 * (peak - w)
        else:
            value -= DROP.get(arm, 0.01) * (w - peak)
        if arm == MAIN and domain == "nocaps" and w == 0:
            value -= DIP
        return value

    @staticmethod
    def rated(source: str, arm: str, stratum: str) -> dict:
        mean = AUDIT_ARM[arm] + AUDIT_STRATUM[stratum] + SOURCE[source]
        return {
            "pairs": 1997,
            "rated": 1990,
            "invalid": 7,
            "render_pairs": 5,
            "captions": 800,
            "overall": {"mean": mean},
            "reward": {"mean": 0.5},
        }


@pytest.fixture(scope="module")
def golden(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("golden")
    study = GoldenTree(root, paper_spec()).write()
    inputs = write_inputs(root, root / "inputs", MACROS)
    out = root / "out"
    build_report(study, inputs, out)
    return root, study, out


def macro_rows(out: Path) -> dict[str, dict]:
    with (out / "numbers.csv").open(newline="", encoding="utf-8") as stream:
        return {row["macro"]: row for row in csv.DictReader(stream)}


def table_rows(out: Path, name: str) -> list[dict]:
    with (out / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def raw_json(study, *parts: str) -> dict:
    return json.loads(study.profile("coco").directory.joinpath(*parts).read_text())


def per_image(study, arm: str) -> np.ndarray:
    """The per-image CIDEr of an arm on COCO, read from the three seeds' files and averaged."""
    directory = study.profile("coco").directory / f"06_evaluation/pcmnet/{arm}"
    return np.mean(
        [
            np.load(directory / f"seed_{seed}/coco/scores/per_image.npz")["CIDEr"]
            for seed in SEED_OFFSET
        ],
        axis=0,
    )


MINUS = r"\ensuremath{-}"
CC = ("coco", "pcmnet")
DOMAINS = ("coco", "flickr30k", "nocaps")  # the test sets of the tables


def cell(source: str, domain: str, arm: str, captioner: str = "pcmnet") -> tuple:
    return (source, captioner, arm, domain)


# macro -> (value, printed): hand-computed. A difference is 0.02 x level difference x factor.
# Factors: coco/coco 1, coco/flickr30k 8, coco/nocaps 15, flickr30k/coco 4, cc3m/coco 7,
# ss1m/coco 10.
HAND = {
    # the gain family, both signs (levels: ours 10, SynC 4, no price 9, random 8, all renders 11)
    "gainOursSyncCocoCoco": (0.12, "0.12"),  # 6 x 1 x 0.02
    "gainOursSyncCocoCocoOne": (0.1, "0.1"),  # 100.2 - 100.1, the CIDEr as the tables print it
    "gainOursSyncFlickrFlickr": (1.32, "1.32"),  # 6 x 11 x 0.02
    "gainOursSyncCocoNocapsOut": (4.32, "4.32"),  # 6 x 36 x 0.02
    "gainOursNoPriceCocoCoco": (0.02, "0.02"),  # (10 - 9) x 1 x 0.02
    "gainNoPriceOursCocoCoco": (-0.02, MINUS + "0.02"),
    "gainRandomSelOursCocoNocaps": (-0.60, MINUS + "0.60"),  # (8 - 10) x 15 x 0.02
    "gainOursAllRenderCocoCoco": (-0.02, MINUS + "0.02"),  # (10 - 11) x 1 x 0.02
    "gainOursRedrawCocoFlickr": (0.48, "0.48"),  # (10 - 7) x 8 x 0.02
    # the control arms of the sampling question (levels: one image 3, related images 7 and 9)
    "gainOursOneImageCocoCocoOne": (0.1, "0.1"),  # 100.2 - 100.1
    "gainOursOneImageCocoFlickrOne": (1.1, "1.1"),  # 101.6 - 100.5
    "gainOursOneImageCocoNocapsOne": (2.10, "2.1"),  # 7 x 15 x 0.02
    "gainOneImageOnPoolCocoFlickrOne": (-0.3, MINUS + "0.3"),  # 100.5 - 100.8
    "gainOneImageOnPoolCocoNocapsOne": (-0.60, MINUS + "0.6"),  # (3 - 5) x 15 x 0.02
    "gainOneImageSyncCocoNocapsOne": (-0.30, MINUS + "0.3"),  # (3 - 4) x 15 x 0.02
    "ciderOneImageCocoCoco": (100.06, "100.06"),  # level 3, factor 1
    "ciderOneImageCocoFlickr": (100.48, "100.48"),  # factor 8
    "ciderOneImageCocoNocaps": (100.90, "100.90"),  # factor 15
    "ciderRelatedOneCocoCoco": (100.14, "100.14"),  # level 7, factor 1
    "ciderRelatedTwoCocoNocaps": (102.70, "102.70"),  # level 9, factor 15
    "perCaptionRelatedTwoCoco": (2.85, "2.85"),  # 1140 pairs of 400 captions
    # the cross-domain gains: each setting has its own cell
    "gainOursSyncCocoFlickr": (0.96, "0.96"),  # 6 x 8 x 0.02
    "gainOursSyncFlickrCoco": (0.48, "0.48"),  # 6 x 4 x 0.02
    "gainOursSyncCcmCoco": (0.84, "0.84"),  # 6 x 7 x 0.02
    "gainOursSyncSsmCoco": (1.20, "1.20"),  # 6 x 10 x 0.02
    "gainCrossMin": (0.5, "0.5"),  # the smallest of the printed gains
    "gainCrossMax": (1.80, "1.8"),  # coco to NoCaps: 6 x 15 x 0.02
    "crossSettingCount": (5, "5"),  # the settings behind gainCrossMin and gainCrossMax
    "captionerCount": (2, "2"),
    "gainRenderMin": (0.1, "0.1"),  # 100.2 - 100.1
    "gainRenderMax": (1.20, "1.2"),  # (10 - 6) x 15 x 0.02
    # the one-component steps from SynC (no render 6, argmax on the pool 5, SynC 4) and the share of
    # the gain of rendering every caption that the main arm reaches on NoCaps
    "gainSingleSumCocoCocoOne": (0.0, "0.0"),  # the sum of two printed gains of 0.0
    "gainSingleSumCocoFlickrOne": (0.6, "0.6"),  # the sum of two printed gains
    "gainSingleSumCocoNocapsOne": (0.90, "0.9"),  # 3 x 15 x 0.02
    "renderGainShareNocaps": (0.8, r"80\%"),  # (10 - 6) / (11 - 6)
    "ciderOursFlickrFlickrOne": (102.2, "102.2"),  # level 10, factor 1 + 3 + 7
    "ciderViecapOursCocoNocapsOne": (103.4, "103.4"),  # level 10, factor 1 + 14 + 2
    "ciderViecapSyncCocoCocoOne": (100.24, "100.2"),  # level 4, factor 1 + 2
    "ciderViecapSyncCocoNocapsOne": (101.36, "101.4"),  # level 4, factor 1 + 14 + 2
    # the published numbers: SynC Flickr30k to COCO is 21.4 in the fake literature, PCM-Net 36.0
    "gapSyncReproducedFlickr": (-68.2, MINUS + "68.2"),  # 32.7 - 100.9 (level 4, factor 11)
    "ciderOrigFlickrCoco": (100.0, "100.00"),
    "ciderSyncCocoCoco": (100.08, "100.08"),
    # shares, counts, exposure sums (the fake's round numbers)
    "renderShareOurs": (0.4, r"40\%"),
    "usedShareSyncCoco": (0.76, r"76\%"),  # 760 of 1000
    "pairsOursCoco": (1150, "1150"),  # 400 + 2 x 200 + 3 x 100 + 5 x 10
    "pairsSyncCoco": (1410, "1410"),
    "singleShareOursCoco": (0.2, r"20.0\%"),
    "manySampleShareOursCoco": (0.6, r"60.0\%"),  # (40 + 50) of 150 samples: rows 4 and 5
    "manyShareOursCoco": (0.4, r"40.0\%"),  # 2 of 5 groups of 10 captions
    "longSampleShareOursCoco": (85 / 150, r"56.7\%"),  # sum k (2 + k) = 85 of 150 samples
    # audit means of the arm's own pairs: arm + stratum
    "judgeOrigCoco": (64.0, "64.0"),
    "judgeSyncCoco": (70.0, "70.0"),
    "judgeOursCoco": (66.0, "66.0"),
    "judgeOursRenderOwnCoco": (70.5, "70.5"),  # 66 + 4.5
    "judgeOursRenderOtherCoco": (63.0, "63.0"),  # 66 - 3
    # selection, settings
    "rendersOursCoco": (400, "400"),
    "windows": (3, "3"),
    "totalSteps": (150, "150"),
    "auditSamplePairs": (2000, "2000"),
}


# The CIDEr macros of the results keep the native scale in ``numbers.csv`` and print it x100; the
# published numbers and the macros that compare with them are already in points.
IN_POINTS: set[str] = set()
NATIVE = {name for name in HAND if name.startswith(("gain", "cider")) and name not in IN_POINTS}


@pytest.mark.parametrize("macro", sorted(HAND))
def test_a_macro_prints_the_number_worked_out_by_hand(golden, macro: str) -> None:
    _, _, out = golden
    value, printed = HAND[macro]
    row = macro_rows(out)[macro]
    assert row["printed"] == printed
    if value is not None:
        scale = 100 if macro in NATIVE else 1
        assert scale * float(row["value"]) == pytest.approx(value, abs=1e-9)


def test_the_largest_reuse_of_the_arm_without_the_price_is_its_pairs_record(golden) -> None:
    _, _, out = golden
    (record,) = [
        r
        for r in table_rows(out, "pairs")
        if (r["profile"], r["arm"]) == ("coco", "repair_no_reuse")
    ]
    assert float(macro_rows(out)["maxReuseNoPriceCoco"]["value"]) == float(record["max_reuse"])


def tex_rows(out: Path, name: str) -> dict[str, list[str]]:
    """The body rows of a table: the cells after the label, by label (``\\rowcolor`` removed)."""
    rows = {}
    for line in (out / "tables" / f"{name}.tex").read_text().splitlines():
        if not line.endswith(r"\\") or line.startswith(("Variant", "Method", " &", r"\multirow")):
            continue
        label, *cells = (part.strip() for part in line.removesuffix(r"\\").split("&"))
        rows[label.replace(r"\rowcolor{oursrow}", "")] = cells
    return rows


def test_the_design_table_prints_the_cells_of_the_records(golden) -> None:
    """Re-rendered from the recipe, the gain in the unit of the gain figure, the largest reuse from
    the arm's pair record, CIDEr from the cells."""
    _, study, out = golden
    arms = {
        "MultiPair": (MAIN, 40),
        "w/o reuse penalty": ("repair_no_reuse", 40),
        "Random selection": ("repair_random", 40),
        "All captions re-rendered": ("repair_all", 100),
        "SD v1.4 generator": ("repair_sd14", 40),
    }
    rows = tex_rows(out, "tab_design")
    assert list(rows) == list(arms)
    gains = {
        r["arm"]: float(r["group_mean_gain"])
        for r in table_rows(out, "selection")
        if r["profile"] == "coco" and r["group"] == "all"
    }
    best = [
        max(round(100 * mean_cider("coco", "pcmnet", arm, d), 1) for arm, _ in arms.values())
        for d in DOMAINS
    ]
    for label, (arm, share) in arms.items():
        metrics = raw_json(study, f"04_pairing/{arm}/summary.json")["data_metrics"]["all"]
        cider = [f"{100 * mean_cider('coco', 'pcmnet', arm, d):.1f}" for d in DOMAINS]
        for cell, value, top in zip(rows[label][4:], cider, best, strict=True):  # the best is bold
            assert cell == (rf"\textbf{{{value}}}" if float(value) == top else value)
        rows[label][4:] = cider
        gain = f"{gains[arm]:.3f}".replace("-", MINUS)  # the unit of the gain figure
        used = f"{100 * metrics['unique_images'] / metrics['pool_images']:.1f}"
        assert rows[label] == [f"{share}", gain, used, str(metrics["max_reuse"]), *cider]
    assert len({row[3] for row in rows.values()}) > 1  # the reuse differs by arm


def test_the_seed_ablation_table_prints_the_seed_cells(golden) -> None:
    """Every cell is the cell's value plus the seed's offset, in the column of its test set, with
    two decimals (the one-decimal means of the main tables are their averages)."""
    _, _, out = golden
    rows = tex_rows(out, "tab_s_seeds_ablation")
    assert len(rows) == 9 + 2 + 3  # the arms, the two headings and the rows of the control arms
    heading = next(label for label in rows if "Variants with fewer images" in label)
    assert list(rows)[-4:] == [
        heading,
        "One-image control",
        "Up to one related image",
        "Up to two related images",
    ]
    for label, arm in (
        ("PCM-Net", "pcmnet"),
        ("SynC", SYNC),
        (r"\quad + both (MultiPair)", MAIN),
        ("One-image control", "repair_one_image"),
    ):
        expected = [
            f"{100 * (mean_cider('coco', 'pcmnet', arm, domain) + SEED_OFFSET[seed]):.2f}"
            for domain in DOMAINS
            for seed in SEED_OFFSET
        ]
        assert rows[label] == expected


def raw_pairs(study, arm: str) -> dict[str, np.ndarray]:
    """The pair file of an arm of the COCO profile, as stage 02 or stage 04 wrote it."""
    directory = study.profile("coco").directory
    base = "02_features_assignment/methods" if arm in ("pcmnet", SYNC) else "04_pairing"
    return dict(np.load(directory / base / arm / "pairs.npz"))


def pairing_counts(study, arm: str) -> tuple[float, float]:
    """The distinct images and the pairs per kept caption of an arm, from the stage's own records
    (a baseline from its pair file by plain numpy: its pairs are distinct)."""
    if arm in ("pcmnet", SYNC):
        listed = raw_pairs(study, arm)["caption_row"]
        each = len(listed) / len(set(listed.tolist()))
        return each, each
    record = raw_json(study, f"04_pairing/{arm}/summary.json")["pairing"]
    histogram = record["pictures_per_caption"]
    kept = record["captions_with_pairs"]
    assert sum(histogram.values()) == kept
    return sum(int(k) * n for k, n in histogram.items()) / kept, record["pairs"] / kept


def test_the_component_table_has_the_images_the_score_and_the_control_row(golden) -> None:
    _, study, out = golden
    rows = tex_rows(out, "tab_components")
    arms = {
        "SynC": SYNC,
        r"\quad + selective re-rendering": "repair_argmax",
        r"\quad + multi-image pairing": "repair_no_render",
        r"\quad + both (MultiPair)": MAIN,
        "One-image control": "repair_one_image",
    }
    assert list(rows) == list(arms)
    for label, arm in arms.items():
        cells = rows[label]
        assert len(cells) == 2 + len(DOMAINS)
        assert cells[0] == f"{pairing_counts(study, arm)[0]:.2f}"
        assert cells[1] == f"{raw_pairs(study, arm)['score'].mean():.3f}"
        bold = [r"\textbf" in cell for cell in cells[2:]]
        assert bold == [arm == MAIN] * len(DOMAINS)  # the main arm has the best CIDEr everywhere
    assert rows["One-image control"][0] == "1.00"  # distinct images, not pairs


def test_the_pairing_table_ends_with_the_block_of_control_arms(golden) -> None:
    _, study, out = golden
    rows = tex_rows(out, "tab_s_pairing")
    labels = list(rows)
    last = labels.index(next(label for label in labels if "Variants with fewer images" in label))
    assert labels[last + 1 :] == [
        "One-image control",
        "Up to one related image",
        "Up to two related images",
    ]
    for arm, label in (
        ("repair_one_image", "One-image control"),
        (MAIN, r"\quad + both (MultiPair)"),
    ):
        cells = rows[label]
        assert len(cells) == 9
        assert cells[1] == f"{pairing_counts(study, arm)[1]:.2f}"  # pairs
        assert cells[2] == f"{pairing_counts(study, arm)[0]:.2f}"  # distinct images
    assert rows["One-image control"][2] == "1.00"


def test_the_viecap_table_holds_our_three_rows_only(golden) -> None:
    _, _, out = golden
    rows = tex_rows(out, "tab_viecap")
    labels = list(rows)
    assert not any(label.startswith(r"\multicolumn") for label in labels)  # no block headings
    assert labels == ["SYN-ViECap", r"\quad + SynC", r"\quad + MultiPair"]  # no reported rows
    assert all(
        r"\textbf" in cell for cell in rows[r"\quad + MultiPair"]
    )  # the best of every column


def test_the_result_tables_hold_no_published_row_of_our_own_arms(golden) -> None:
    _, _, out = golden
    for name in ("tab_indomain", "tab_crossdomain", "tab_sources", "tab_viecap"):
        for label in tex_rows(out, name):
            assert r"\cite{pcmnet}" not in label and r"\cite{sync}" not in label
            assert r"^{\S}" not in label
    # the main arm carries the mark of a second text-to-image model in every table of cited methods
    for name in ("tab_indomain", "tab_crossdomain", "tab_sources"):
        labels = list(tex_rows(out, name))
        assert labels[-3:] == ["PCM-Net", r"\quad + SynC", r"\quad + MultiPair$^{\ddagger}$"]
        assert sum("ddagger" in label for label in labels) == 1
    indomain = list(tex_rows(out, "tab_indomain"))
    assert sum("PCM-Net" in label for label in indomain) == 1
    for name in ("tab_indomain", "tab_crossdomain", "tab_sources"):
        text = (out / "tables" / f"{name}.tex").read_text()
        # one under the header and one between the text-only and the synthetic-image methods (the
        # groups of the published rows); none before ours
        assert text.count(r"\midrule") == 2


def test_the_reproduction_table_reads_the_second_captioner_in_two_settings(golden) -> None:
    _, _, out = golden
    rows = tex_rows(out, "tab_reproduction")
    for domain, setting, (baseline, plug_in) in (
        ("coco", "COCO", ("30.8", "32.2")),
        ("nocaps", "NoCaps", ("70.5", "72.7")),
    ):
        cells = rows[rf"COCO $\Rightarrow$ {setting}"]
        ours = [
            f"{100 * mean_cider('coco', 'viecap', arm, domain):.1f}" for arm in ("pcmnet", SYNC)
        ]
        assert cells == [baseline, ours[0], plug_in, ours[1]]


def test_the_gains_follow_the_cells_by_formula(golden) -> None:
    """Every gain macro of the main arm over SynC equals the formula of its own cell."""
    _, _, out = golden
    rows = macro_rows(out)
    for name, subject, control in (
        ("gainOursSyncCocoCoco", cell("coco", "coco", MAIN), cell("coco", "coco", SYNC)),
        (
            "gainOursSyncCocoNocapsNear",
            cell("coco", "nocaps-near", MAIN),
            cell("coco", "nocaps-near", SYNC),
        ),
        (
            "gainOursSyncFlickrCoco",
            cell("flickr30k", "coco", MAIN),
            cell("flickr30k", "coco", SYNC),
        ),
        ("gainOursSyncSsmCoco", cell("ss1m", "coco", MAIN), cell("ss1m", "coco", SYNC)),
    ):
        assert float(rows[name]["value"]) * 100 == pytest.approx(points(subject, control))


SPICE_SUFFIX = {"precision": "pr", "recall": "re", "f": "f"}


def spice_cell(
    study, arm: str, benchmark: str, category: str, part: str, source="coco", captioner="pcmnet"
) -> float:
    """The mean over the seeds of the mean over the test images of a per-image SPICE value (x100),
    from the per-image arrays of the seeds."""
    directory = study.profile(source).directory / f"06_evaluation/{captioner}/{arm}"
    column = f"spice_{category}_{SPICE_SUFFIX[part]}"
    return float(
        np.mean(
            [
                100
                * np.nanmean(
                    np.load(directory / f"seed_{seed}/{benchmark}/scores/per_image.npz")[column]
                )
                for seed in SEED_OFFSET
            ]
        )
    )


def test_the_content_table_prints_the_means_of_the_per_image_spice_tuples(golden) -> None:
    _, study, out = golden
    rows = tex_rows(out, "tab_content")
    arms = {
        "PCM-Net": "pcmnet",
        "SynC": SYNC,
        r"\quad + selective re-rendering": "repair_argmax",
        r"\quad + multi-image pairing": "repair_no_render",
        r"\quad + both (MultiPair)": MAIN,
        "One-image control": "repair_one_image",
    }
    assert [label for label in rows if label in arms] == list(arms)
    for label, arm in arms.items():
        cells = rows[label]
        expected = [
            f"{100 * mean_cider('coco', 'pcmnet', arm, 'coco') / 3:.1f}",  # BLEU-4: CIDEr / 3
            *(
                f"{spice_cell(study, arm, 'coco', category, part):.1f}"
                for category, part in (
                    ("All", "precision"),
                    ("All", "recall"),
                    ("Object", "f"),
                    ("Attribute", "f"),
                    ("Color", "f"),
                    ("Cardinality", "f"),
                )
            ),
        ]
        assert cells == expected
    assert len(set(map(tuple, (rows[label][1:3] for label in arms)))) > 1  # the arms differ


def printed(value: float) -> float:
    """A value as the text prints it, at one decimal."""
    return float(f"{value:.1f}")


def test_the_spice_macros_are_the_differences_of_the_per_image_means(golden) -> None:
    _, study, out = golden
    rows = macro_rows(out)

    def gap(name: str, subject: str, control: str, benchmark: str, category: str, part: str, **at):
        found = printed(spice_cell(study, subject, benchmark, category, part, **at)) - printed(
            spice_cell(study, control, benchmark, category, part, **at)
        )  # the difference of the two values as the text prints them
        assert float(rows[name]["value"]) == pytest.approx(found), name
        return found

    for test, key in (("coco", "CocoCoco"), ("flickr30k", "CocoFlickr"), ("nocaps", "CocoNocaps")):
        gap(f"precisionGainOursOneImage{key}", MAIN, "repair_one_image", test, "All", "precision")
        gap(f"recallGainOursOneImage{key}", MAIN, "repair_one_image", test, "All", "recall")
        gap(
            f"colorFGainOneImageOnPool{key}",
            "repair_one_image",
            "repair_argmax",
            test,
            "Color",
            "f",
        )
        bleu = printed(100 * mean_cider("coco", "pcmnet", MAIN, test) / 3) - printed(
            100 * mean_cider("coco", "pcmnet", "repair_one_image", test) / 3
        )
        assert float(rows[f"bleuGainOursOneImage{key}"]["value"]) * 100 == pytest.approx(bleu)
    gap("objectFGainSyncOrigCocoCoco", SYNC, "pcmnet", "coco", "Object", "f")
    gap("cardinalityFGainOursSyncCocoCoco", MAIN, SYNC, "coco", "Cardinality", "f")
    gap("colorFGainOursSyncSsmCoco", MAIN, SYNC, "coco", "Color", "f", source="ss1m")
    gap(
        "objectFGainOursSyncFlickrFlickr",
        MAIN,
        SYNC,
        "flickr30k",
        "Object",
        "f",
        source="flickr30k",
    )
    gap("colorFGainViecapOursSyncCocoCoco", MAIN, SYNC, "coco", "Color", "f", captioner="viecap")
    assert (
        len({float(rows[name]["value"]) for name in rows if name.startswith("precisionGain")}) == 2
    )


def test_the_band_recall_is_the_mean_over_the_seeds_of_hits_over_instances(golden) -> None:
    _, study, out = golden
    objects = table_rows(out, "objects")
    (mean,) = [
        row
        for row in objects
        if (
            row["profile"],
            row["captioner"],
            row["arm"],
            row["benchmark"],
            row["seed"],
            row["band"],
        )
        == ("coco", "pcmnet", SYNC, "coco", "mean", "1")
    ]
    hits = [
        raw_json(study, f"06_evaluation/pcmnet/{SYNC}/seed_{seed}/coco/extended.json")["chair"][
            "recall_by_band"
        ][1]["hits"]
        for seed in SEED_OFFSET
    ]
    assert float(mean["hits"]) == pytest.approx(np.mean(hits)) and len(set(hits)) > 1


def test_the_rarity_bins_are_those_of_the_main_arms_first_seed(fresh) -> None:
    """The bins are defined by the references, so any fit has the same; the report takes the main
    arm's first seed and no other file."""
    from caption_curation.report import tidy_text
    from caption_curation.report.outputs import BuildContext

    _, study, inputs = fresh()
    directory = study.profile("coco").directory / "06_evaluation/pcmnet"

    def rarity_rows(study) -> list[dict]:
        built = tidy_text.image_groups(BuildContext(Records(study, inputs)))
        return [row for row in built.tables["image_groups"] if row["grouping"] == "rarity"]

    before = rarity_rows(study)
    other = np.zeros(12, dtype=np.int64)
    for arm, seed in ((SYNC, 1234), (MAIN, 1236)):  # not the main arm's first seed
        np.savez(
            directory / f"{arm}/seed_{seed}/coco/extended_per_image.npz",
            rarity_cider__rarity_bin=other,
        )
    assert rarity_rows(study) == before
    np.savez(
        directory / f"{MAIN}/seed_1234/coco/extended_per_image.npz", rarity_cider__rarity_bin=other
    )
    assert rarity_rows(study) != before


def test_a_readings_file_that_lacks_a_seed_of_the_profile_is_refused(fresh) -> None:
    from caption_curation.report import tidy_results
    from caption_curation.report.outputs import BuildContext

    _, study, inputs = fresh()
    path = study.profile("coco").directory / "06_evaluation/pcmnet/sync/readings.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(row for row in rows if row["seed"] != "1236")
    with pytest.raises(BadInputError, match="holds the seeds"):
        tidy_results.results_long(BuildContext(Records(study, inputs)))
