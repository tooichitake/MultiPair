"""The command's build: the files, the manifest, a second run, a changed input, the smoke list of
what was not built and the data dictionary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from caption_curation.report.build import MANIFEST, build_report
from caption_curation.report.errors import (
    ChangedInputError,
    MacroError,
    MissingArmError,
    MissingInputError,
)
from caption_curation.report.manifest import OUTPUT_NAMES, OUTPUTS
from caption_curation.report.numbers import Format
from caption_curation.utils.integrity import sha256_file
from fakes.dictionaries import check_written_tree, file_pattern
from fakes.report_tree import SourceSpec


def declares(output, written: set[str]) -> bool:
    """The files an output wrote are the files it declares: every file matches a declared name
    (a name with ``<placeholders>`` stands for any number of files) and every declared name
    without a placeholder was written."""
    patterns = [file_pattern(name) for name in output.files]
    plain = {name for name in output.files if "<" not in name}
    return plain <= written and all(any(p.match(name) for p in patterns) for name in written)


def tree_bytes(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir()) if path.is_file()}


@pytest.fixture(scope="module")
def formal(tmp_path_factory: pytest.TempPathFactory):
    from caption_curation.report.macros import MACROS
    from fakes.report_inputs import write_inputs
    from fakes.report_tree import TreeWriter, paper_spec

    root = tmp_path_factory.mktemp("formal")
    study = TreeWriter(root, paper_spec(), smoke=False).write()
    inputs = write_inputs(root, root / "inputs", MACROS)
    manifest = build_report(study, inputs, root / "out")
    return root, study, inputs, manifest


def test_a_formal_report_builds_every_output_and_names_nothing_it_could_not_build(formal) -> None:
    _, _, _, manifest = formal
    assert manifest["mode"] == "formal" and manifest["not_built"] == {"outputs": {}, "macros": {}}
    assert set(manifest["outputs"]) == set(OUTPUT_NAMES)
    assert manifest["study_id"] == "synthetic"
    # both records of the study are named with the SHA-256 of their file
    assert manifest["protocols"] == [
        {"path": "protocol.json", "sha256": "p" * 64},
        {"path": "protocol-controls.json", "sha256": "c" * 64},
    ]
    assert manifest["profiles"][0]["captioners"]["viecap"]["arms"] == [
        "sync",
        "pcmnet",
        "repair",
    ]
    # every arm of the COCO profile names the profile file and the record it was trained under
    records = manifest["profiles"][0]["captioners"]["pcmnet"]["records"]
    assert records["repair"] == {"profile": "configs/coco-pcmnet.toml", "protocol_sha256": "p" * 64}
    assert records["repair_one_image"] == {
        "profile": "configs/coco-pcmnet-controls.toml",
        "protocol_sha256": "c" * 64,
    }


def test_the_manifest_hashes_what_the_report_read_and_wrote(formal) -> None:
    root, _, _, manifest = formal
    out = root / "out"
    assert json.loads((out / MANIFEST).read_text()) == manifest
    for output in OUTPUTS:
        entry = manifest["outputs"][output.name]
        assert declares(output, set(entry["files"])) or not output.files
        for file, digest in entry["files"].items():
            assert sha256_file(out / file) == digest
        for name, digest in entry["inputs"].items():
            assert (
                sha256_file(root / name if not Path(name).is_absolute() else Path(name)) == digest
            )
            assert manifest["inputs"][name] == digest
    assert not manifest["outputs"]["results_long"]["files"].keys() - {"results_long.csv"}
    assert any(name.endswith("examples.json") for name in manifest["outputs"]["inputs"]["inputs"])
    assert sorted(manifest["inputs"]) == list(manifest["inputs"])


def test_the_inputs_folder_is_opened_once_by_the_inputs_output_and_its_tables_are_not_written(
    formal,
) -> None:
    root, _, _, manifest = formal
    opened = manifest["outputs"]["inputs"]["inputs"]
    for name in ("literature.csv", "history.csv", "examples.json"):
        assert any(path.endswith(name) for path in opened), name
    assert manifest["outputs"]["inputs"]["files"] == {}
    behind_numbers = manifest["outputs"]["numbers"]["inputs"]
    assert not any(path.endswith(("literature.csv", "history.csv")) for path in behind_numbers)
    assert not {"literature.csv", "history.csv"} & {path.name for path in (root / "out").iterdir()}


def test_a_second_build_is_the_first_but_for_the_date(formal) -> None:
    root, study, inputs, manifest = formal
    before = tree_bytes(root / "out")
    again = build_report(study, inputs, root / "out")
    after = tree_bytes(root / "out")
    assert {k: v for k, v in after.items() if k != MANIFEST} == {
        k: v for k, v in before.items() if k != MANIFEST
    }
    assert {k: v for k, v in again.items() if k != "date"} == {
        k: v for k, v in manifest.items() if k != "date"
    }
    assert set(after) >= {"numbers.csv", "macros.tex", "data_dictionary.json"}


def test_what_the_report_wrote_is_described_by_its_data_dictionary(formal) -> None:
    root, _, _, _ = formal
    dictionary = check_written_tree(root / "out")
    assert "manifest.json" in dictionary["files"] and "macros.tex" in dictionary["files"]


def test_the_macros_hold_the_numbers_of_the_tables(formal) -> None:
    out = formal[0] / "out"
    text = (out / "macros.tex").read_text()
    assert text.count("\\newcommand") == len((out / "numbers.csv").read_text().splitlines()) - 1
    assert "\\newcommand{\\ciderOursCocoCoco}" in text


def test_the_macros_of_the_scores_the_views_and_the_caption_views_are_cells_of_the_tables(
    formal,
) -> None:
    out = formal[0] / "out"

    def read(name: str) -> list[dict]:
        with (out / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    macros = {row["macro"]: row for row in read("numbers.csv")}
    pairs = {(r["profile"], r["arm"]): r for r in read("pairs.csv")}
    for name, arm in (
        ("alignSyncCoco", "sync"),
        ("alignNoRenderCoco", "repair_no_render"),
        ("alignOursCoco", "repair"),
        ("alignOnPoolCoco", "repair_argmax"),
    ):
        assert macros[name]["printed"] == f"{float(pairs[('coco', arm)]['mean_score']):.3f}"
    views = {row["kind"]: row for row in read("view_similarity.csv") if row["profile"] == "coco"}
    for name, kind in (
        ("simOwnRelatedSdCoco", "own_related_sd"),
        ("simRedrawnCoco", "redrawn"),
        ("simUnrelatedCoco", "unrelated"),
    ):
        assert macros[name]["printed"] == Format(2).printed(float(views[kind]["mean_similarity"]))
    settings = {
        (r["captioner"], r["section"], r["key"]): r["value"]
        for r in read("hyperparameters.csv")
        if r["profile"] == "coco"
    }
    steps = float(settings[("pcmnet", "derived", "total_steps")])
    batch = float(settings[("pcmnet", "pcmnet", "batch_size")])
    kept = float(pairs[("coco", "sync")]["kept_captions"])
    assert float(macros["captionViews"]["value"]) == pytest.approx(steps * batch / kept)
    assert macros["captionViews"]["printed"] == f"{round(steps * batch / kept):,}"


def test_an_input_that_changed_since_the_report_in_the_directory_was_made_stops_the_build(
    fresh,
) -> None:
    root, study, inputs = fresh()
    out = root / "out"
    build_report(study, inputs, out)
    before = tree_bytes(out)
    record = study.profile("coco").directory / "06_evaluation/pcmnet/sync/readings.csv"
    record.write_text(record.read_text() + "\n")
    with pytest.raises(ChangedInputError) as caught:
        build_report(study, inputs, out)
    assert "readings.csv" in str(caught.value) and "Repair" in str(caught.value)
    assert tree_bytes(out) == before  # nothing was written
    (out / MANIFEST).unlink()
    build_report(study, inputs, out)  # the changed input builds a new report


def test_a_formal_report_stops_when_the_study_lacks_what_an_output_needs(fresh) -> None:
    spec = {"coco": SourceSpec("coco", {"pcmnet": ("sync", "pcmnet")}, audit_arms=("sync",))}
    _, study, inputs = fresh(spec, smoke=False)
    with pytest.raises(MissingArmError) as caught:
        build_report(study, inputs, study.root / "out")
    assert "repair" in str(caught.value) or "extended" in str(caught.value)


def unbuilt_files(manifest: dict) -> tuple[str, ...]:
    """The files of the outputs a manifest lists as not built (the dictionary does not match
    them)."""
    missing = manifest["not_built"]["outputs"]
    return tuple(file for output in OUTPUTS if output.name in missing for file in output.files)


def test_a_smoke_report_lists_the_outputs_and_macros_it_could_not_build(fresh) -> None:
    spec = {
        "coco": SourceSpec(
            "coco",
            {"pcmnet": ("sync", "repair")},
            extended=False,
            audit_arms=("sync", "repair"),
        )
    }
    root, study, inputs = fresh(spec)
    manifest = build_report(study, inputs, root / "out")
    missing = manifest["not_built"]["outputs"]
    assert set(missing) == {output.name for output in OUTPUTS if study.unmet(output.needs)}
    assert {"diversity", "objects", "orderings", "gain_hist"} <= set(missing)
    assert {"tab_indomain", "tab_components", "tab_s_seeds", "tab_v4_audit"} <= set(missing)
    assert {"tab_content"} <= set(missing)  # no extended metrics
    assert not {"results_long", "pairs"} & set(missing)
    assert missing["diversity"] == ["extended metrics of coco/pcmnet"]
    assert "the arm repair_all of coco/pcmnet" in missing["orderings"]
    assert "the profile flickr30k" in missing["tab_indomain"]
    macros = manifest["not_built"]["macros"]
    assert "gainOursSyncFlickrFlickr" in macros and "ciderSyncCocoCoco" not in macros
    assert not (root / "out" / "diversity.csv").exists()
    assert not (root / "out" / "tables" / "tab_indomain.tex").exists()
    check_written_tree(root / "out", unverified=unbuilt_files(manifest))


def test_a_formal_report_stops_at_a_macro_it_cannot_resolve(fresh) -> None:
    _, study, inputs = fresh(smoke=False)
    history = inputs / "history.csv"
    kept = [
        line
        for line in history.read_text().splitlines()
        if not line.startswith("syncParityCosine,")
    ]
    history.write_text("\n".join(kept) + "\n")
    with pytest.raises(MacroError, match="syncParityCosine"):
        build_report(study, inputs, study.root / "out")


def test_a_missing_input_stops_the_report(fresh) -> None:
    root, study, inputs = fresh()
    (inputs / "history.csv").unlink()
    with pytest.raises(MissingInputError):
        build_report(study, inputs, root / "out")


def test_every_output_reads_exactly_the_kinds_of_record_its_manifest_entry_declares(
    written, inputs
) -> None:
    from fnmatch import fnmatch

    from caption_curation.report.outputs import BuildContext
    from caption_curation.report.read import KINDS, Records

    records = Records(written[1], inputs)
    ctx = BuildContext(records)
    used: set[str] = set()
    for output in OUTPUTS:
        with records.collecting() as seen:
            built = output.builder(ctx)
        used |= seen.kinds
        ctx.tables.update(built.tables | built.memory)
        assert all(any(fnmatch(kind, p) for p in output.reads) for kind in seen.kinds), output.name
        assert all(any(fnmatch(kind, p) for kind in seen.kinds) for p in output.reads), output.name
        written = {f"{stem}.csv" for stem in built.tables} | set(built.texts) | set(built.files)
        assert declares(output, written), output.name
    assert used == set(KINDS)  # no record kind is declared that no output reads


def test_a_builder_that_reads_a_kind_its_entry_does_not_declare_stops_the_build(fresh) -> None:
    from dataclasses import replace

    from caption_curation.report.errors import ReportError

    root, study, inputs = fresh()
    pairs = next(output for output in OUTPUTS if output.name == "pairs")
    undeclared = replace(pairs, reads=("baseline_metrics",))
    with pytest.raises(ReportError, match="does not declare"):
        build_report(study, inputs, root / "out", (undeclared,))


def _without(spec: dict, source: str, **change) -> dict:
    import dataclasses

    spec = dict(spec)
    if change:
        spec[source] = dataclasses.replace(spec[source], **change)
    else:
        del spec[source]
    return spec


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        (lambda spec: _without(spec, "cc3m"), "the profile cc3m"),
        (
            lambda spec: _without(
                spec, "coco", captioners={"pcmnet": spec["coco"].captioners["pcmnet"]}
            ),
            "the captioner viecap of coco",
        ),
        (
            lambda spec: _without(spec, "flickr30k", audit_arms=()),
            "the audit of the arm sync of flickr30k",
        ),
        (
            lambda spec: _without(spec, "ss1m", audit_arms=("sync",)),
            "the audit of the arm repair of ss1m",
        ),
    ],
)
def test_a_formal_study_that_is_not_the_papers_study_stops_before_any_output(
    fresh, edit, named: str
) -> None:
    from fakes.report_tree import paper_spec

    _, study, inputs = fresh(edit(paper_spec()), smoke=False)
    with pytest.raises(MissingArmError, match="the study of the paper") as caught:
        build_report(study, inputs, study.root / "out")
    assert named in str(caught.value) and not (study.root / "out").exists()


def test_the_macros_of_the_related_images_and_their_use_are_the_cells_of_their_tables(
    built: Path,
) -> None:
    def read(name: str) -> list[dict]:
        with (built / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    macros = {row["macro"]: row for row in read("numbers.csv")}
    views = {(row["profile"], row["kind"]): row for row in read("view_similarity.csv")}
    for name, profile, kind in (
        ("simOwnRelatedSdCoco", "coco", "own_related_sd"),
        ("simRedrawnCoco", "coco", "redrawn"),
        ("simUnrelatedCoco", "coco", "unrelated"),
    ):
        found = float(views[profile, kind]["mean_similarity"])
        assert macros[name]["printed"] == Format(2).printed(found)
    assert "simRedrawnFlickr" not in macros  # only the COCO study redraws the images
    use = {(r["profile"], r["arm"], r["measure"], r["group"]): r for r in read("render_use.csv")}
    for name, key in (
        ("poorKeptOursCoco", ("coco", "repair", "retained", "poorly_matched")),
        ("poorKeptSyncSsm", ("ss1m", "sync", "retained", "poorly_matched")),
        ("renderOwnPairedOursCcm", ("cc3m", "repair", "render_paired_own", "rendered_kept")),
        (
            "originalOwnPairedOursFlickr",
            ("flickr30k", "repair", "original_paired_own", "rendered_kept"),
        ),
        ("secondOwnRedrawCoco", ("coco", "repair_sd14", "render_paired_own", "renders")),
        ("ownImageShareNoRenderCoco", ("coco", "repair_no_render", "own_image", "kept")),
    ):
        assert macros[name]["printed"] == f"{100 * float(use[key]['value']):.1f}" + r"\%"
    judge = {row["arm"]: row for row in read("judge_controls.csv")}
    assert macros["judgeCaptionsOursCoco"]["printed"] == f"{float(judge['repair']['mean']):.1f}"
    assert macros["judgeCaptionsOneImageCoco"]["printed"] == (
        f"{float(judge['repair_one_image']['mean']):.1f}"
    )
    assert macros["simCaptionRelatedCoco"]["printed"] == Format(2).printed(
        float(views["coco", "caption_related"]["mean_similarity"])
    )
    photos = {(r["profile"], r["measure"]): r for r in read("same_photo.csv")}
    for name, key, fmt in (
        ("samePhotoRelatedShareCoco", ("coco", "related_same_photo"), Format(1, percent=True)),
        (
            "samePhotoRelatedShareFlickr",
            ("flickr30k", "related_same_photo"),
            Format(1, percent=True),
        ),
        ("simSamePhotoCaptionsCoco", ("coco", "caption_similarity"), Format(2)),
        ("simSamePhotoCaptionsFlickr", ("flickr30k", "caption_similarity"), Format(2)),
    ):
        assert macros[name]["printed"] == fmt.printed(float(photos[key]["value"]))
    assert {profile for profile, _ in photos} == {"coco", "flickr30k"}  # one caption per image
    flows = {int(r["flow"]): r for r in read("related_flows.csv")}
    for flow, word in ((1, "One"), (2, "Two"), (3, "Three")):
        assert (
            macros[f"scoreFlow{word}Coco"]["printed"] == f"{float(flows[flow]['mean_score']):.3f}"
        )
    assert macros["ownImageShareSyncCoco"]["printed"] == (
        f"{100 * float(use['coco', 'sync', 'own_image', 'kept']['value']):.1f}" + r"\%"
    )
    assert "relatedPairShareOursCoco" not in macros and "renderCostRatio" not in macros
    for name in ("citedSyncCcmCoco", "citedSyncSsmCoco"):  # SynC's own numbers (ViT-L/14 rows)
        assert macros[name]["kind"] == "input" and macros[name]["source_file"] == "literature.csv"
    assert "recallRareSyncCoco" not in macros and "bandEdgeTwo" not in macros
