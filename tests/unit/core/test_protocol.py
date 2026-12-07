"""The protocol record: written from the profiles, required by stage 05."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from caption_curation.config import Config
from caption_curation.config.scopes import HOST_KEYS
from caption_curation.context import RunContext, StageNotReadyError, load_project_config
from caption_curation.evaluation.selection import RULE
from caption_curation.protocol import (
    CHECKED,
    METHOD_SECTIONS,
    REPAIR,
    STATEMENT,
    protocol_entry,
    record_path,
    require_protocol,
    write_protocol,
)
from caption_curation.stages import training as training_stage
from caption_curation.stages import training_fits
from caption_curation.utils.integrity import IntegrityError, WarningLog, sha256_file
from caption_curation.utils.io import read_json, read_jsonl, write_json, write_jsonl
from fakes.paths import CONFIGS, commit_all
from fakes.profiles import HOST_CHANGES, RESULT_CHANGES

PROFILE = "configs/study.toml"
VIECAP_PROFILE = "configs/study-viecap.toml"
OUT = "protocols/r22-protocol.json"
# A profile of the same study and run tree that trains other arms under a record of its own.
CONTROLS_PROFILE = "configs/study-controls.toml"
CONTROLS_OUT = "protocols/r22-protocol-controls.json"
CONTROLS = (
    'extends = "study.toml"\n'
    f'[experiment]\nprotocol = "{CONTROLS_OUT}"\n'
    '[training]\nmethods = ["repair_related1", "repair_one_image"]\n'
)


def nocaps_annotation() -> dict:
    domains = ["in-domain"] * 2 + ["near-domain"] * 3 + ["out-domain"] * 4
    return {"images": [{"domain": domain} for domain in domains]}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A git repository (one commit) with the real dataset catalog, three annotation files with
    their inventories, one profile that trains two arms on COCO and decodes COCO and NoCaps and one
    ViECap profile."""
    (tmp_path / "configs").mkdir()
    shutil.copy(CONFIGS / "datasets.toml", tmp_path / "configs/datasets.toml")
    for key, name, content in (
        ("coco_karpathy", "dataset_coco.json", {"images": []}),
        ("coco_karpathy", "dataset_flickr30k.json", {"images": []}),
        ("nocaps_val", "nocaps_val_4500_captions.json", nocaps_annotation()),
    ):
        write_json(tmp_path / "data/raw" / key / name, content)
    for key, members in (
        ("coco_karpathy", ("dataset_coco.json", "dataset_flickr30k.json")),
        ("nocaps_val", ("nocaps_val_4500_captions.json",)),
    ):
        write_jsonl(
            tmp_path / f"data/raw/inventory/{key}.jsonl",
            [{"member": member, "sha256": f"sha-{member}", "size": 1} for member in members],
        )
    (tmp_path / PROFILE).write_text(
        '[training]\nmethods = ["sync", "pcmnet"]\n[evaluation]\nbenchmarks = ["coco", "nocaps"]\n',
        encoding="utf-8",
    )
    probe = tmp_path / "src/caption_curation/probe.py"
    probe.parent.mkdir(parents=True)
    probe.write_text("x = 1\n", encoding="utf-8")  # a file of the package the record hashes
    (tmp_path / VIECAP_PROFILE).write_text(
        '[training]\nmethods = ["sync"]\ncaptioner = "viecap"\n'
        '[evaluation]\nbenchmarks = ["coco"]\n',
        encoding="utf-8",
    )
    commit_all(tmp_path)
    return tmp_path


def context(root: Path, method: str = "sync", *, profile: str = PROFILE, **sections) -> RunContext:
    """The training context of ``method`` of the profile, with sections of its config replaced."""
    config = load_project_config(profile, root)
    for name, changes in sections.items():
        config = dataclasses.replace(
            config, **{name: dataclasses.replace(getattr(config, name), **changes)}
        )
    return RunContext(root, config, "training", method)


def write(root: Path, profile: str = PROFILE) -> dict:
    return write_protocol(root, [profile], root / OUT)


def commit_edits(root: Path) -> None:
    """Commit what is staged or modified (the repository exists already)."""
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@test"]
    subprocess.run([*git, "add", "-A", "--", "configs"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "edit"], check=True)


def test_the_record_names_the_rule_the_profile_and_its_benchmarks(root):
    record = write(root)
    assert read_json(root / OUT) == record
    assert record["schema"] == "protocol-v1" and record["study_id"] == "paper-l6-r22"
    assert record["selection"]["rule"] == RULE  # one source for the sentence
    assert record["selection"]["metric"] == "CIDEr" and record["checkpoints"]["content"]
    entry = record["profiles"][PROFILE]
    assert entry["arms"] == ["sync", "pcmnet"] and entry["seeds"] == [1234, 1235, 1236]
    assert (entry["captioner"], entry["precision"], entry["run"]) == ("pcmnet", "bf16", "coco")
    assert entry["windows"] == 16 and entry["budget_reference"] == "sync"
    assert entry["recipe"]["batch_size"] == 128 and "model" not in entry["recipe"]
    assert entry["model"] == {} and entry["retrieval"] == {}  # PCM-Net: no network section
    assert entry["metrics"][-2:] == ["CIDEr", "SPICE"] and entry["extended_metrics"] is True
    assert entry["benchmarks"] == [
        {
            "name": "coco",
            "split": "test",
            "annotation_sha256": "sha-dataset_coco.json",
            "images": 5000,
            "subsets": {},
        },
        {
            "name": "nocaps",
            "split": "validation",
            "annotation_sha256": "sha-nocaps_val_4500_captions.json",
            "images": 4500,  # the catalog's validation_images; the subsets are counted in the file
            "subsets": {"in": 2, "near": 3, "out": 4},
        },
    ]
    assert entry["config_identity"] == load_project_config(PROFILE, root).identity


def test_the_statement_claims_what_the_authors_say_and_names_what_stage_05_checks(root):
    record = write(root)
    assert (
        record["statement"]
        == STATEMENT
        == (
            "The hyper-parameters of the profiles below were not chosen on a test split. Stage 05 "
            "checks, for every fit, the arms, seeds, windows, recipe, network, retrieval table, "
            "benchmarks and the settings of the pair and picture pipeline against these profiles."
        )
    )
    # every field the second sentence names is one the check compares (the arm by its listing)
    assert {"seeds", "windows", "recipe", "model", "retrieval", "benchmarks"} <= set(CHECKED)
    assert "method_sections" in CHECKED


def test_the_record_names_the_code_it_was_written_from(root):
    (root / "configs/untracked.toml").write_text("[training]\n", encoding="utf-8")
    identity = write(root)["source_identity"]
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert identity["git_head"] == head
    assert identity["git_dirty"] is True  # an untracked profile is part of the code identity
    assert {"source_tree_sha256", "source_files"} <= set(identity)
    assert "git_commit" not in read_json(root / OUT)


def test_a_record_is_not_written_while_a_tracked_file_differs_from_the_last_commit(root):
    profile = root / PROFILE
    profile.write_text(profile.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match=r"Tracked files differ.*study\.toml") as error:
        write(root)
    assert "Commit them first" in str(error.value.repair)
    assert not (root / OUT).exists()
    subprocess.run(["git", "-C", str(root), "add", PROFILE], check=True)  # staged is not committed
    with pytest.raises(IntegrityError, match="Tracked files differ"):
        write(root)
    commit_edits(root)
    assert write(root)["source_identity"]["git_dirty"] is False


def test_unrelated_untracked_files_do_not_stop_the_record(root):
    (root / "configs/scratch.toml").write_text("x = 1\n", encoding="utf-8")
    (root / "src/new.py").parent.mkdir(exist_ok=True)
    (root / "src/new.py").write_text("x = 1\n", encoding="utf-8")
    write(root)
    assert (root / OUT).is_file()


def git_in(root: Path, *arguments: str) -> None:
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@test"]
    subprocess.run([*git, *arguments], check=True)


def test_a_profile_git_does_not_track_stops_the_record(root):
    """The record names the commit its profiles are in: a profile that is in no commit is not."""
    scratch = "configs/scratch-profile.toml"
    (root / scratch).write_text('[training]\nmethods = ["sync"]\n', encoding="utf-8")
    with pytest.raises(IntegrityError, match=r"not tracked by git.*scratch-profile\.toml") as error:
        write(root, scratch)
    assert "Commit the profiles" in str(error.value.repair)
    assert not (root / OUT).exists()
    git_in(root, "add", scratch)
    git_in(root, "commit", "-q", "-m", "profile")
    assert scratch in write(root, scratch)["profiles"]


def test_a_file_the_profile_extends_and_the_dataset_catalog_must_be_tracked_too(root):
    (root / "configs/untracked-base.toml").write_text("[training]\nwindows = 8\n", encoding="utf-8")
    (root / "configs/extending.toml").write_text(
        'extends = "untracked-base.toml"\n', encoding="utf-8"
    )
    git_in(root, "add", "configs/extending.toml")
    git_in(root, "commit", "-q", "-m", "profile")
    with pytest.raises(IntegrityError, match=r"not tracked by git.*untracked-base\.toml"):
        write(root, "configs/extending.toml")
    git_in(root, "add", "configs/untracked-base.toml")
    git_in(root, "commit", "-q", "-m", "base")
    assert write(root, "configs/extending.toml")["profiles"]["configs/extending.toml"]
    git_in(root, "rm", "-q", "--cached", "configs/datasets.toml")
    git_in(root, "commit", "-q", "-m", "catalog out of git")
    with pytest.raises(IntegrityError, match=r"not tracked by git.*datasets\.toml"):
        write(root, "configs/extending.toml")


def test_a_record_needs_a_git_checkout(root):
    shutil.rmtree(root / ".git")
    with pytest.raises(IntegrityError, match="not a git checkout"):
        write(root)
    assert not (root / OUT).exists()


def test_a_protocol_entry_is_json_ready(root):
    entry = protocol_entry(load_project_config(PROFILE, root), root)
    assert json.loads(json.dumps(entry)) == entry


def test_a_written_record_is_required_and_its_hash_is_returned(root):
    write(root)
    assert require_protocol(context(root)) == sha256_file(root / OUT)
    assert require_protocol(context(root, "pcmnet")) == sha256_file(root / OUT)


def test_a_smoke_profile_needs_no_record_and_reads_none(root):
    assert not (root / OUT).exists()
    assert require_protocol(context(root, experiment={"smoke": True})) is None


def test_a_missing_record_stops_with_the_way_to_write_one(root):
    with pytest.raises(IntegrityError, match="does not exist") as error:
        require_protocol(context(root))
    assert error.value.repair == REPAIR and "tools/write_protocol.py" in REPAIR


@pytest.mark.parametrize(
    ("field", "other"),
    [
        ("run", "elsewhere"),
        ("source", "flickr30k"),
        ("captioner", "viecap"),
        ("precision", "fp32"),
        ("seeds", [1234]),
        ("windows", 12),
        ("budget_reference", "pcmnet"),
        ("recipe", {"batch_size": 64}),
        ("model", {"depth": 6}),
        ("retrieval", {"coco": {"vocabulary": "x", "threshold": 0.4}}),
        ("metrics", ["CIDEr"]),
        ("extended_metrics", False),
        ("benchmarks", []),
        ("method_sections", {"selection": {}}),
    ],
)
def test_a_profile_that_differs_from_its_entry_in_any_checked_field_is_refused(root, field, other):
    assert set(CHECKED) >= {field}
    record = write(root)
    record["profiles"][PROFILE][field] = other
    write_json(root / OUT, record)
    with pytest.raises(IntegrityError, match=rf"differs from the protocol record .*\['{field}'\]"):
        require_protocol(context(root))


def test_the_profile_side_of_a_difference_is_refused_too(root):
    write(root)
    with pytest.raises(IntegrityError, match=r"\['windows'\]"):
        require_protocol(context(root, training={"windows": 12}))
    with pytest.raises(IntegrityError, match=r"\['recipe'\]"):
        require_protocol(context(root, pcmnet={"batch_size": 64}))


def test_a_viecap_profile_that_changes_its_network_is_refused(root):
    """The network (GPT-2 and the mapping network) decides what a ViECap fit is: it is a field of
    the record, not only a difference of the configuration identity."""
    entry = write(root, VIECAP_PROFILE)["profiles"][VIECAP_PROFILE]
    assert entry["captioner"] == "viecap" and entry["model"]["depth"] == 12
    assert "model" not in entry["recipe"] and set(entry["retrieval"]) >= {"coco"}
    assert "vocabulary_directory" not in entry["recipe"]  # a location, a host key
    assert require_protocol(context(root, profile=VIECAP_PROFILE))
    config = load_project_config(VIECAP_PROFILE, root)
    smaller = dataclasses.replace(config.viecap.model, depth=6)
    with pytest.raises(IntegrityError, match=r"differs from the protocol record .*\['model'\]"):
        require_protocol(
            context(root, profile=VIECAP_PROFILE, viecap={"model": smaller}),
        )
    # a hyper-parameter of the recipe is a difference of the recipe, not of the network
    with pytest.raises(IntegrityError, match=r"\['recipe'\]"):
        require_protocol(context(root, profile=VIECAP_PROFILE, viecap={"batch_size": 64}))


def test_a_record_of_another_study_or_schema_is_refused(root):
    record = write(root)
    write_json(root / OUT, {**record, "study_id": "other-study"})
    with pytest.raises(IntegrityError, match="not a protocol-v1 record of study"):
        require_protocol(context(root))
    write_json(root / OUT, {**record, "schema": "protocol-v0"})
    with pytest.raises(IntegrityError, match="not a protocol-v1 record"):
        require_protocol(context(root))


def test_an_unlisted_profile_or_arm_is_refused(root):
    record = write(root)
    write_json(root / OUT, {**record, "profiles": {"configs/other.toml": {}}})
    with pytest.raises(IntegrityError, match="is not listed in the protocol record"):
        require_protocol(context(root))
    record["profiles"][PROFILE]["arms"] = ["pcmnet"]
    write_json(root / OUT, record)
    with pytest.raises(IntegrityError, match=r"The arm sync is not listed"):
        require_protocol(context(root))
    assert require_protocol(context(root, "pcmnet"))  # the listed arm still trains


def test_another_configuration_identity_only_warns(root):
    write(root)
    WarningLog.bind(root / "warnings.jsonl")
    try:
        # the audit is not a field of the record, and it is part of the identity
        sha = require_protocol(context(root, audit={"sample_pairs": 100}))
    finally:
        WarningLog.bind(None)
    assert sha == sha256_file(root / OUT)
    warned = [row for row in read_jsonl(root / "warnings.jsonl") if row["kind"] == "protocol"]
    assert (
        len(warned) == 1 and "differs from the one the protocol record saw" in warned[0]["message"]
    )


def profile_of(section: str) -> str:
    """The profile that trains the captioner whose recipe ``section`` is (the record names the
    recipe of the captioner the profile trains and no other)."""
    return VIECAP_PROFILE if section == "viecap" else PROFILE


@pytest.mark.parametrize(("section", "key"), HOST_KEYS, ids=lambda item: str(item).strip("()'"))
def test_a_host_key_changes_neither_the_check_nor_the_identity(root, section, key):
    """Where something lives and how fast it runs is not in the record: moving a cache or a bank,
    or another machine file, does not send a finished record back to be written again."""
    profile = profile_of(section)
    write(root, profile)
    WarningLog.bind(root / "warnings.jsonl")
    try:
        other = {key: HOST_CHANGES[(section, key)]}
        sha = require_protocol(context(root, profile=profile, **{section: other}))
    finally:
        WarningLog.bind(None)
    assert sha == sha256_file(root / OUT)
    assert not (root / "warnings.jsonl").exists()


def test_every_section_of_the_configuration_is_recorded_or_named_as_not_recorded():
    sections = {field.name for field in dataclasses.fields(Config) if field.name != "path"}
    stated = (*RECORDED_SECTIONS, *UNRECORDED_SECTIONS)
    assert set(stated) == sections, "a section of Config is in none of the lists of this test"
    assert len(stated) == len(sections), "a section is in two lists"


def test_the_record_names_the_settings_of_the_pair_and_picture_pipeline(root):
    sections = write(root)["profiles"][PROFILE]["method_sections"]
    assert list(sections) == list(METHOD_SECTIONS)
    assert sections["selection"]["poor_match_share"] == 0.0737
    assert sections["sync"]["keep_ratio"] == 0.9
    for section, key in HOST_KEYS:  # where something lives is not what the study fixes
        assert section not in sections or key not in sections[section], (section, key)


# The field of the entry that names each recorded section's settings.
FIELD_OF = {
    **dict.fromkeys(METHOD_SECTIONS, "method_sections"),
    "training": "windows",
    "pcmnet": "recipe",
    "viecap": "recipe",
    "evaluation": "extended_metrics",
}


# The sections the record names and those it does not, stated here and not read from the module's
# lists, so that a wrong label fails: the settings of the pair and picture pipeline whole, and the
# recipe, windows and metrics of the fits by the entry's own fields.
RECORDED_SECTIONS = (
    "source",
    "models",
    "sync",
    "sd_pool",
    "sd_pool_execution",
    "render",
    "render_execution",
    "redraw",
    "selection",
    "training",
    "pcmnet",
    "viecap",
    "evaluation",
)
UNRECORDED_SECTIONS = ("experiment", "audit")


def test_the_whole_sections_of_the_record_are_the_first_of_the_sections_it_names():
    assert RECORDED_SECTIONS[: len(METHOD_SECTIONS)] == METHOD_SECTIONS
    assert set(RECORDED_SECTIONS[len(METHOD_SECTIONS) :]) == set(FIELD_OF) - set(METHOD_SECTIONS)


@pytest.mark.parametrize("section", RECORDED_SECTIONS)
def test_a_result_changing_key_of_every_recorded_section_is_refused(root, section):
    """One setting of every section the record names: a section labelled recorded that is not
    compared fails here."""
    profile = profile_of(section)
    write(root, profile)
    field = FIELD_OF[section]
    with pytest.raises(IntegrityError, match=rf"differs from the protocol record .*\['{field}'\]"):
        require_protocol(context(root, profile=profile, **{section: RESULT_CHANGES[section]}))


@pytest.mark.parametrize("section", UNRECORDED_SECTIONS)
def test_a_key_of_a_section_the_record_does_not_name_passes_the_check_and_warns(root, section):
    write(root)
    WarningLog.bind(root / "warnings.jsonl")
    try:
        sha = require_protocol(context(root, **{section: RESULT_CHANGES[section]}))
    finally:
        WarningLog.bind(None)
    assert sha == sha256_file(root / OUT)
    assert [row["kind"] for row in read_jsonl(root / "warnings.jsonl")] == ["protocol"]


def test_a_second_record_is_not_written_over_the_first_by_the_tool(root):
    from fakes.paths import load_tool

    tool = load_tool("write_protocol")
    assert tool.main(["--profile", PROFILE], root=root) == 0
    assert (root / OUT).is_file()
    with pytest.raises(SystemExit):  # the tool refuses to overwrite
        tool.main(["--profile", PROFILE], root=root)
    assert tool.main(["--profile", PROFILE, "--replace"], root=root) == 0


@pytest.fixture
def two_records(root: Path) -> Path:
    """The study with a second profile, committed, and both records written: the first from the
    two profiles that name the default record, the second from the profile that names its own."""
    (root / CONTROLS_PROFILE).write_text(CONTROLS, encoding="utf-8")
    commit_edits(root)
    write_protocol(root, [PROFILE, VIECAP_PROFILE], root / OUT)
    write_protocol(root, [CONTROLS_PROFILE], root / CONTROLS_OUT)
    return root


def test_a_study_has_a_record_per_group_of_profiles_and_writing_one_leaves_the_other(root):
    (root / CONTROLS_PROFILE).write_text(CONTROLS, encoding="utf-8")
    commit_edits(root)
    first = write_protocol(root, [PROFILE, VIECAP_PROFILE], root / OUT)
    before = (root / OUT).read_bytes()
    second = write_protocol(root, [CONTROLS_PROFILE], root / CONTROLS_OUT)
    assert (root / OUT).read_bytes() == before  # the first record is not touched
    assert first["study_id"] == second["study_id"] == "paper-l6-r22"
    assert list(first["profiles"]) == [PROFILE, VIECAP_PROFILE]
    assert list(second["profiles"]) == [CONTROLS_PROFILE]
    entry, main = second["profiles"][CONTROLS_PROFILE], first["profiles"][PROFILE]
    assert entry["arms"] == ["repair_related1", "repair_one_image"]
    # the same run tree, recipe and pipeline settings: only the arms (and the identity) differ
    assert {name for name in CHECKED if entry[name] != main[name]} == set()
    assert entry["run"] == main["run"] == "coco"
    assert entry["config_identity"] != main["config_identity"]
    assert sha256_file(root / OUT) != sha256_file(root / CONTROLS_OUT)


def test_a_profile_is_checked_against_the_record_it_names_and_no_other(two_records):
    root = two_records
    main, controls = sha256_file(root / OUT), sha256_file(root / CONTROLS_OUT)
    assert require_protocol(context(root, "sync")) == main
    assert require_protocol(context(root, "sync", profile=VIECAP_PROFILE)) == main
    assert require_protocol(context(root, "repair_one_image", profile=CONTROLS_PROFILE)) == controls
    # an arm is trained by the profile that lists it: neither record lists the other's arms
    with pytest.raises(IntegrityError, match="The arm sync is not listed"):
        require_protocol(context(root, "sync", profile=CONTROLS_PROFILE))
    with pytest.raises(IntegrityError, match="The arm repair_related1 is not listed"):
        require_protocol(context(root, "repair_related1"))
    # a profile pointed at the other record is not listed there
    stray = context(
        root, "repair_one_image", profile=CONTROLS_PROFILE, experiment={"protocol": OUT}
    )
    with pytest.raises(IntegrityError, match="is not listed in the protocol record"):
        require_protocol(stray)
    # the second record gone: its profile stops, the profiles of the first do not
    (root / CONTROLS_OUT).unlink()
    with pytest.raises(IntegrityError, match="does not exist"):
        require_protocol(context(root, "repair_one_image", profile=CONTROLS_PROFILE))
    assert require_protocol(context(root, "pcmnet")) == main


def test_the_fits_of_a_profile_carry_the_record_of_that_profile(two_records):
    """Stage 05 accepts the finished fits of its own record only: a fit of an arm of the first
    record is no fit of the second and the other way round."""
    root = two_records
    main, controls = sha256_file(root / OUT), sha256_file(root / CONTROLS_OUT)
    for profile, method, own, other in (
        (PROFILE, "sync", main, controls),
        (CONTROLS_PROFILE, "repair_one_image", controls, main),
    ):
        ctx = context(root, method, profile=profile)
        protocol = require_protocol(ctx)
        assert protocol == own
        job = ctx.stage_directory("training", method) / "seed_1234/job.json"
        write_json(job, {"protocol_sha256": own})
        training_stage.require_fits_of_the_record(ctx, [1234], protocol)
        write_json(job, {"protocol_sha256": other})
        with pytest.raises(IntegrityError, match="another protocol record"):
            training_stage.require_fits_of_the_record(ctx, [1234], protocol)


def test_a_record_is_written_to_the_path_its_profiles_name(root):
    (root / CONTROLS_PROFILE).write_text(CONTROLS, encoding="utf-8")
    commit_edits(root)
    assert record_path(root, [PROFILE, VIECAP_PROFILE]) == (root / OUT).resolve()
    assert record_path(root, [CONTROLS_PROFILE]) == (root / CONTROLS_OUT).resolve()
    # the profiles of two records are not written into one file ...
    with pytest.raises(IntegrityError, match="name different protocol records"):
        record_path(root, [PROFILE, CONTROLS_PROFILE])
    with pytest.raises(IntegrityError, match="name different protocol records"):
        write_protocol(root, [PROFILE, CONTROLS_PROFILE], root / OUT)
    # ... and a profile is not written into the record of another profile
    with pytest.raises(IntegrityError, match="train under the record"):
        write_protocol(root, [CONTROLS_PROFILE], root / OUT)
    with pytest.raises(IntegrityError, match="train under the record"):
        write_protocol(root, [PROFILE], root / CONTROLS_OUT)
    assert not (root / OUT).exists() and not (root / CONTROLS_OUT).exists()


def test_the_tool_writes_each_record_where_its_profiles_name_it(root):
    from fakes.paths import load_tool

    (root / CONTROLS_PROFILE).write_text(CONTROLS, encoding="utf-8")
    commit_edits(root)
    tool = load_tool("write_protocol")
    assert tool.main(["--profile", PROFILE, "--profile", VIECAP_PROFILE], root=root) == 0
    before = (root / OUT).read_bytes()
    # without --out the record is the one the profile names; --out may repeat it
    assert tool.main(["--profile", CONTROLS_PROFILE, "--out", CONTROLS_OUT], root=root) == 0
    assert list(read_json(root / CONTROLS_OUT)["profiles"]) == [CONTROLS_PROFILE]
    with pytest.raises(SystemExit):  # an existing record is kept
        tool.main(["--profile", CONTROLS_PROFILE], root=root)
    assert tool.main(["--profile", CONTROLS_PROFILE, "--replace"], root=root) == 0
    # the record of the other profiles cannot be replaced by this profile's
    with pytest.raises(IntegrityError, match="train under the record"):
        tool.main(["--profile", CONTROLS_PROFILE, "--out", OUT, "--replace"], root=root)
    assert (root / OUT).read_bytes() == before


def test_stage_05_requires_the_record_before_it_looks_at_anything_else(root):
    ctx = context(root)
    with pytest.raises(IntegrityError, match="does not exist"):
        training_stage.preflight(ctx)
    write(root)
    # the record is in order: the next thing the stage needs is the arm's pairs (stage 02)
    with pytest.raises(StageNotReadyError):
        training_stage.preflight(ctx)
    # a smoke profile needs no record
    with pytest.raises(StageNotReadyError):
        training_stage.preflight(context(root, experiment={"smoke": True}))


def test_a_concurrent_child_of_a_formal_profile_needs_the_record_too(root, monkeypatch):
    ctx = context(root)
    monkeypatch.setenv("CAPTION_CURATION_ROOT", str(root))  # the child sets it; restored after
    monkeypatch.setattr(training_fits, "open_context", lambda *args, **kwargs: ctx)
    arguments = ["--config", PROFILE, "--root", str(root), "--method", "sync", "--seed", "1234"]
    with pytest.raises(IntegrityError, match="does not exist"):
        training_fits.main(arguments)


def code_warnings(root: Path) -> list[dict]:
    path = root / "warnings.jsonl"
    return [row for row in read_jsonl(path) if row["kind"] == "code"] if path.exists() else []


def test_a_changed_source_tree_warns_and_an_unchanged_one_does_not(root):
    """The record is compared with the code it was written from by the hash of the package
    sources, not by the commit: committing the record itself moves the commit."""
    write(root)
    git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@test"]
    subprocess.run([*git, "add", "-A", "--", "protocols"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "record"], check=True)  # the record's own commit
    WarningLog.bind(root / "warnings.jsonl")
    try:
        assert require_protocol(context(root))
        assert code_warnings(root) == []
        (root / "src/caption_curation/probe.py").write_text("x = 2\n", encoding="utf-8")
        sha = require_protocol(context(root))  # warns, never stops
    finally:
        WarningLog.bind(None)
    assert sha == sha256_file(root / OUT)
    warned = code_warnings(root)
    assert len(warned) == 1 and "differs from the one the protocol record" in warned[0]["message"]
    assert warned[0]["expected"] != warned[0]["actual"]
