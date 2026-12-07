"""The report on the tiny project: both captioners, the arms the report compares, the audit and the
selection analysis, run through the stages and then through ``python -m caption_curation.report
--smoke``.

The profile trains four PCM-Net arms (SynC, the PCM-Net data, the main arm and the arm that renders
every caption) and audits the first three, and a second profile trains the first three with the
ViECap captioner (the toy network and tokenizer of the unit fakes). Everything the report builds is
read from what the stages wrote.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from caption_curation.models.viecap import ViecapModel
from caption_curation.report import cli, paper_layout, table_arms
from caption_curation.report.macros import MACROS
from caption_curation.report.manifest import OUTPUT_NAMES, OUTPUTS
from caption_curation.stages import viecap_prepare as prepare_module
from caption_curation.utils.integrity import sha256_file
from caption_curation.utils.io import read_json, read_jsonl
from fakes import report_pictures as fake_pictures
from fakes import viecap_stage
from fakes.dictionaries import check_written_tree
from fakes.report_inputs import write_inputs
from fakes.viecap_data import FakeNlp
from fakes.viecap_model import TINY
from integration import tiny_project
from integration.render_project import PROFILE
from integration.tiny_project import CONFIG, Tiny, edit_profile

pytestmark = [
    pytest.mark.slow,
    pytest.mark.usefixtures("arms_fit_the_tiny_project", "render_fakes"),
]
MAIN, FULL = "repair", "repair_all"
# What the tiny project cannot serve (output -> a fragment of the reason a smoke report gives).
NOT_BUILT = {
    "tab_indomain": "the profile flickr30k",
    "tab_crossdomain": "the profile flickr30k",
    "tab_sources": "the profile cc3m",
    "tab_s_seeds": "the profile flickr30k",
    "tab_reproduction": "the profile flickr30k",
    "tab_v4_audit": "the profile flickr30k",
    "tab_pairs_sources": "the profile flickr30k",
    "tab_s_derived": "the profile flickr30k",
    "tab_content": "the arm repair_argmax",
    "spice_parts": "the profile flickr30k",
    "render_use": "the profile flickr30k",
    "view_similarity": "the profile flickr30k",
    "same_photo": "the profile flickr30k",
    "related_flows": "the arm repair_related1",
    "tab_related": "the profile flickr30k",
    "judge_controls": "the arm repair_one_image",
    "tab_components": "the arm repair_argmax",
    "tab_design": "the arm repair_no_reuse",
    "tab_s_seeds_ablation": "the arm repair_argmax",
    "tab_s_pairing": "the arm repair_no_render",
    "tab_viecap": "the metric SPICE of coco/viecap",
    "tab_s_viecap": "the metric METEOR",
    "fig_analysis": "the arm repair_argmax",  # panels (a, b) show every COCO arm
    "fig_s_pairs_sources": "the profile flickr30k",  # one row per caption source
}
BUILT_TABLES = {
    "tab_hyperparameters",
    "tab_s_exposure",
    "tab_s_features",
    "tab_s_selection",
}
BUILT_FIGURES = {
    "fig_gain",
    "fig_teaser",
    "fig_qual_captions",
    "fig_qual_selected",
    "fig_qual_pairs",
    "fig_qual_multi",
}
PCMNET = ("sync", "pcmnet", MAIN, FULL)
VIECAP = ("sync", "pcmnet", MAIN)
VIECAP_CONFIG = "configs/tiny-viecap.toml"
VIECAP_PROFILE = """extends = "tiny.toml"

[training]
captioner = "viecap"
methods = ["sync", "pcmnet", "repair"]

[audit]
arms = []

[viecap]
batch_size = 4
warmup_steps = 2
beam_size = 2
max_length = 6
decode_batch_size = 4
max_entities = 3

[viecap.model]
{model}
"""


def toml_model() -> str:
    return "\n".join(
        f"{key} = {json.dumps(value)}" for key, value in dataclasses.asdict(TINY).items()
    )


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tiny_project.build(tmp_path_factory.mktemp("clone"))
    edit_profile(root, 'methods = ["sync", "pcmnet"]', f"methods = {json.dumps(list(PCMNET))}")
    edit_profile(root, 'arms = ["sync"]', 'arms = ["sync", "pcmnet", "repair"]')
    with (root / CONFIG).open("a", encoding="utf-8") as stream:
        stream.write("\n[sync]\nkeep_ratio = 0.5\n" + PROFILE)
    (root / VIECAP_CONFIG).write_text(VIECAP_PROFILE.format(model=toml_model()), encoding="utf-8")
    return root


@pytest.fixture
def viecap_fakes(tiny: Tiny, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ViECap seams of the unit tests (tokenizer, entity tagger, text encoder, network) on the
    tiny project: its vocabularies, GPT-2 snapshot directory and entity banks are made here."""
    root = tiny.root
    if not (root / "data/raw/viecap_vocabulary").is_dir():
        viecap_stage.write_vocabularies(root)
        revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
        snapshot = root / f"models/huggingface/models--openai-community--gpt2/snapshots/{revision}"
        snapshot.mkdir(parents=True)
    encoder = viecap_stage.ToyTextEncoder()
    monkeypatch.setattr(prepare_module, "Gpt2Tokenizer", viecap_stage.toy_tokenizer)
    monkeypatch.setattr(prepare_module, "open_text_encoder", lambda ctx: encoder)
    monkeypatch.setattr(prepare_module, "load_tagger", lambda path: FakeNlp(viecap_stage.NOUNS))
    monkeypatch.setattr(
        ViecapModel, "pretrained", classmethod(lambda cls, config, snapshot: cls(config))
    )


def tiny_examples(tiny: Tiny) -> dict:
    """``examples.json`` of the tiny project: the five figures of the paper with the counts its
    six test images allow and, as the teaser caption, the first caption of the main arm's render
    set that the arm pairs with an own picture and with pictures of other captions."""
    stage = tiny.stage("04_pairing", MAIN)
    pairs, renders = np.load(stage / "pairs.npz"), np.load(stage / "renders.npz")
    own, other = (set(pairs["caption_row"][pairs["role"] == role].tolist()) for role in (1, 2))
    teaser = next(int(row) for row in renders["caption_row"] if row in own and row in other)
    document = fake_pictures.examples_document(count=2)
    document["figures"]["teaser"]["ids"][0]["caption_row"] = teaser
    test_images = read_jsonl(tiny.stage("01_prepare") / "benchmarks/coco/test/images.jsonl")
    selected = document["figures"]["qualitative_selected"]["ids"]
    for item, record in zip(selected, test_images, strict=False):
        item["image_id"] = record["image_id"]
        item.pop("reference_word", None)  # the tiny references are not the synthetic study's
    # the CIDEr margin of the named images is tested on the synthetic study, not the tiny one
    document["figures"]["qualitative_selected"]["filters"].pop("cider_margin")
    for figure in ("qualitative_captions", "qualitative_selected"):
        entry = document["figures"][figure]
        entry.get("rule", entry)["filters"]["fit_seed"] = 1234
    return document


def table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.incremental
class TestReport:
    def test_the_pcmnet_arms_run_their_stages_and_the_audit_once_after_them(
        self, tiny: Tiny
    ) -> None:
        for arm in PCMNET:
            tiny.run("--method", arm)
        assert not tiny.stage("07_audit").exists()  # no single arm audits the source
        tiny.run("--stage", "audit")
        assert tiny.receipt("07_audit")["status"] == "complete"
        paired = read_json(tiny.stage("07_audit", MAIN) / "judge.json")["paired"]
        assert "sample:pcmnet" in paired

    def test_the_viecap_arms_train_in_the_same_run_tree(self, tiny: Tiny, viecap_fakes) -> None:
        for arm in VIECAP:
            tiny.run("--method", arm, config=VIECAP_CONFIG)
        assert (tiny.root / "runs/tiny/tiny/05_training/viecap/sync").is_dir()
        assert (tiny.root / "runs/tiny/tiny/06_evaluation/pcmnet/sync").is_dir()

    def run_report(self, tiny: Tiny, out: Path) -> dict:
        inputs = write_inputs(
            tiny.root, tiny.root / "report-inputs", MACROS, examples=tiny_examples(tiny)
        )
        argv = ["--smoke", "--profile", CONFIG, "--profile", VIECAP_CONFIG]
        assert cli.main([*argv, "--inputs", str(inputs), "--out", str(out)]) == 0
        return read_json(out / "manifest.json")

    def test_the_report_builds_every_output_the_project_can_serve(self, tiny: Tiny) -> None:
        out = tiny.root / "report"
        manifest = self.run_report(tiny, out)
        assert manifest["mode"] == "smoke" and manifest["protocols"] == []
        built, missing = set(manifest["outputs"]), set(manifest["not_built"]["outputs"])
        assert built | missing == set(OUTPUT_NAMES) and not built & missing
        # what the tiny project cannot serve, and why: one source, four arms and two metrics (the
        # extended metrics run: the six tiny images share one rarity bin, so the other bins are
        # empty and their means are null), so the tables of the other sources, of the nine arms
        # and of the five metrics are listed, not built
        reasons = manifest["not_built"]["outputs"]
        assert set(reasons) == set(NOT_BUILT), sorted(set(reasons) ^ set(NOT_BUILT))
        for name, fragment in NOT_BUILT.items():
            assert any(fragment in reason for reason in reasons[name]), (name, reasons[name])
        assert built & {name for name in OUTPUT_NAMES if name.startswith("tab_")} == BUILT_TABLES
        assert built & {name for name in OUTPUT_NAMES if name.startswith("fig_")} == BUILT_FIGURES
        for output in manifest["outputs"].values():
            for file in output["files"]:
                assert (out / file).is_file()
        assert (out / "data_dictionary.json").is_file()

    def test_the_tables_of_the_paper_the_project_can_build_are_read_from_its_records(
        self, tiny: Tiny
    ) -> None:
        out = tiny.root / "report"
        selection = (out / "tables/tab_s_selection.tex").read_text()
        share = next(
            float(row["recipe_share"])
            for row in table(out / "selection.csv")
            if row["arm"] == MAIN and row["group"] == "all"
        )
        assert f"Selection of {100 * share:.0f}\\%" in selection and "Oracle" in selection
        hyper = (out / "tables/tab_hyperparameters.tex").read_text()
        assert "SYN-ViECap" in hyper and "FLUX.2-klein-4B" in hyper and "Seeds & 1234 \\\\" in hyper
        exposure = (out / "tables/tab_s_exposure.tex").read_text()
        assert exposure.count("\\midrule") == 2 and table_arms.title(MAIN) in exposure

    def test_the_windows_of_the_fits_of_each_captioner_are_recorded(self, tiny: Tiny) -> None:
        out = tiny.root / "report"
        assert not (out / "figures/fig_analysis.pdf").exists()  # panels (a, b) need every arm
        windows = table(out / "windows_long.csv")
        for captioner in ("pcmnet", "viecap"):
            arms = {row["arm"] for row in windows if row["captioner"] == captioner}
            assert arms >= set(paper_layout.CORE)

    def test_the_tables_hold_the_fits_of_both_captioners_and_the_analysis(self, tiny: Tiny) -> None:
        out = tiny.root / "report"
        results = table(out / "results_long.csv")
        fits = {(row["captioner"], row["arm"]) for row in results}
        assert fits == {("pcmnet", arm) for arm in PCMNET} | {("viecap", arm) for arm in VIECAP}
        assert {row["seed"] for row in results} == {"1234", "mean"}
        assert {row["domain"] for row in results} == {
            "coco",
            "flickr30k",
            "nocaps",
            "nocaps-in",
            "nocaps-near",
            "nocaps-out",
        }
        assert {row["ordering"] for row in table(out / "orderings.csv")} >= {
            "all",
            "repair",
            "oracle",
        }
        assert {row["arm"] for row in table(out / "audit.csv")} == {"sync", "pcmnet", MAIN}
        keys = {row["key"] for row in table(out / "audit_paired.csv") if row["arm"] == MAIN}
        assert "sample:pcmnet" in keys
        wall = {row["stage"] for row in table(out / "cost.csv")}
        assert wall >= {"prepare", "features_assignment", "selection", "pairing", "training"}
        assert {row["captioner"] for row in table(out / "windows_long.csv")} == {"pcmnet", "viecap"}
        assert all(row["pairs"] for row in table(out / "pairs.csv"))
        # the extended metrics run on the tiny benchmarks: the diversity and the objects of every
        # arm and benchmark, and the length and the rarity groups of the image groups (the six
        # images share one rarity bin)
        diversity = table(out / "diversity.csv")
        assert {(row["captioner"], row["arm"]) for row in diversity} == fits
        assert {row["benchmark"] for row in diversity} == {"coco", "flickr30k", "nocaps"}
        assert {row["band"] for row in table(out / "objects.csv")} >= {"all", "0", "1", "2", "3"}
        groups = table(out / "image_groups.csv")
        assert {row["grouping"] for row in groups} == {"all", "length", "rarity"}
        assert {row["group"] for row in groups if row["grouping"] == "rarity"} == {"1"}

    def test_what_the_report_wrote_is_described_and_a_second_run_changes_only_the_date(
        self, tiny: Tiny
    ) -> None:
        out = tiny.root / "report"
        manifest = read_json(out / "manifest.json")
        missing = manifest["not_built"]["outputs"]
        files = [file for output in OUTPUTS if output.name in missing for file in output.files]
        check_written_tree(out, unverified=tuple(files))
        before = {path.name: path.read_bytes() for path in out.rglob("*") if path.is_file()}
        first = read_json(out / "manifest.json")
        second = self.run_report(tiny, out)
        after = {path.name: path.read_bytes() for path in out.rglob("*") if path.is_file()}
        assert {k: v for k, v in after.items() if k != "manifest.json"} == {
            k: v for k, v in before.items() if k != "manifest.json"
        }
        assert {k: v for k, v in second.items() if k != "date"} == {
            k: v for k, v in first.items() if k != "date"
        }

    def test_the_example_figures_show_the_pictures_and_captions_the_stages_wrote(
        self, tiny: Tiny
    ) -> None:
        """The picks, the pictures and the fragments from the tiny project's own records: its
        test images, pool pictures and renders (fake FLUX files in the bank), the chosen-window
        predictions of its fits and the render gain of the arm that renders every caption. What
        the tiny data cannot show: SynC's pool has no shared picture (the most reused picture is
        used once, so the teaser has no other captions) and the toy captioner says ``field`` for
        every image (no CHAIR object, so no word is marked); the marks are tested on the
        synthetic study."""
        out = tiny.root / "report"
        manifest = read_json(out / "manifest.json")
        built = set(manifest["outputs"])
        assert {
            "examples",
            "fig_teaser",
            "fig_qual_captions",
            "fig_qual_selected",
        } <= built
        assert {"fig_qual_pairs", "fig_qual_multi"} <= built
        rows = table(out / "examples.csv")
        pictures = [row for row in rows if row["role"] == "picture"]
        assert {row["picture_kind"] for row in pictures} == {"SD", "FLUX", "test"}
        for row in pictures:  # the file the record names, hashed into the manifest
            path = tiny.root / row["picture_file"]
            assert sha256_file(path) == row["picture_sha256"]
            assert manifest["inputs"][row["picture_file"]] == row["picture_sha256"]
        window = read_json(tiny.stage("06_evaluation", "sync") / "seed_1234/coco/window.json")
        stored = {
            r["image_id"]: r["caption"] for r in read_jsonl(tiny.root / window["predictions"])
        }
        shown = [row for row in rows if row["slot"] == "sync" and row["role"] == "prediction"]
        assert shown and all(row["text"] == stored[row["image_id"]] for row in shown)
        assert {row["fit_seed"] for row in shown} == {"1234"}
        gain = np.load(tiny.stage("04_pairing", FULL) / "metrics/render_gain.npz")
        teaser = next(row for row in rows if row["figure"] == "teaser" and row["slot"] == "caption")
        render = next(
            row for row in rows if row["figure"] == "teaser" and row["slot"] == "own_render"
        )
        position = int(np.flatnonzero(gain["caption_row"] == int(teaser["caption_row"]))[0])
        assert float(render["siglip2"]) == pytest.approx(float(gain["fit_render"][position]))
        for name in (
            "fig_qual_captions",
            "fig_qual_selected",
            "fig_qual_pairs",
            "fig_qual_multi",
        ):
            text = (out / "figures" / f"{name}.tex").read_text()
            included = [part.split("}")[0] for part in text.split("{figures/")[1:]]
            assert included and all((out / "figures" / file).is_file() for file in included)
        for name, size in {"qual_test0.jpg": (540, 405), "tz_own_sd.jpg": (384, 384)}.items():
            assert Image.open(out / "figures" / name).size == size

    def test_every_macro_the_tiny_project_can_serve_has_its_source_listed(self, tiny: Tiny) -> None:
        out = tiny.root / "report"
        rows = table(out / "numbers.csv")
        assert rows and all(row["source_file"] and row["source_field"] for row in rows)
        text = (out / "macros.tex").read_text()
        assert text.count("\\newcommand") == len(rows)
        left_out = read_json(out / "manifest.json")["not_built"]["macros"]
        assert not set(left_out) & {row["macro"] for row in rows}
        assert len(rows) + len(left_out) == len(MACROS)
