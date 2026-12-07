"""The study of a report from smoke profiles and from a protocol record."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation.protocol import CHECKED, SCHEMA
from caption_curation.report import studies
from caption_curation.report.errors import BadInputError, ProfileChangedError
from caption_curation.report.study import Need
from fakes.paths import REPOSITORY


def test_smoke_profiles_of_a_source_are_one_run_with_two_captioners() -> None:
    study = studies.study_from_profiles(
        REPOSITORY,
        [Path("configs/coco-smoke.toml"), Path("configs/coco-viecap-smoke.toml")],
    )
    assert study.smoke and study.protocols == () and study.study_id == "paper-l6-r22"
    (coco,) = study.profiles
    assert coco.source == "coco" and coco.run == "coco-smoke"
    assert coco.directory == REPOSITORY / "runs/paper-l6-r22/coco-smoke"
    pcmnet, viecap = coco.entry("pcmnet"), coco.entry("viecap")
    # the COCO smoke trains the baselines and the main arm (the 100 % arm only up to its pairs),
    # the ViECap smoke the baseline arm alone, on one seed
    assert pcmnet.arms == ("sync", "pcmnet", "repair", "repair_all") and pcmnet.windows == 2
    assert pcmnet.audit_arms == ("sync", "pcmnet", "repair") and viecap.audit_arms == ()
    assert viecap.arms == ("pcmnet",) and viecap.windows == 2 and viecap.seeds == (1234,)
    assert pcmnet.benchmarks == ("coco", "flickr30k", "nocaps") and pcmnet.seeds == (
        1234,
        1235,
        1236,
    )
    assert coco.arms() == ("pcmnet", "sync", "repair", "repair_all")  # registry order


def test_a_formal_profile_is_not_a_smoke_report() -> None:
    with pytest.raises(BadInputError, match="not a smoke profile"):
        studies.study_from_profiles(REPOSITORY, [Path("configs/coco.toml")])


def test_two_smoke_profiles_of_one_captioner_and_source_are_refused() -> None:
    with pytest.raises(BadInputError, match="trains the arms"):
        studies.study_from_profiles(
            REPOSITORY, [Path("configs/coco-smoke.toml"), Path("configs/coco-smoke.toml")]
        )


def test_the_needs_of_an_output_are_checked_against_the_study() -> None:
    study = studies.study_from_profiles(REPOSITORY, [Path("configs/coco-smoke.toml")])
    assert study.unmet((Need("coco", "pcmnet", ("sync",)),)) == []
    assert study.unmet((Need("coco", "viecap"),)) == ["the captioner viecap of coco"]
    assert study.unmet((Need("flickr30k"),)) == ["the profile flickr30k"]
    assert study.unmet(
        (Need("coco", "pcmnet", ("repair_no_render",), ("nocaps",), extended=True),)
    ) == ["the arm repair_no_render of coco/pcmnet"]


def record(tmp_path: Path, entry: dict) -> Path:
    path = tmp_path / "protocol.json"
    path.write_text(
        json.dumps(
            {"schema": SCHEMA, "study_id": "paper-l6-r22", "profiles": {"configs/coco.toml": entry}}
        )
    )
    return path


@pytest.fixture
def entry(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The entry ``protocol_entry`` resolves for configs/coco.toml (the catalog is not read)."""
    stored = {name: name for name in CHECKED} | {
        "run": "coco",
        "source": "coco",
        "arms": ["sync", "repair"],
    }
    monkeypatch.setattr(studies, "protocol_entry", lambda config, root: dict(stored))
    return dict(stored)


def test_a_formal_study_is_the_profiles_of_the_protocol_record(tmp_path: Path, entry: dict) -> None:
    path = record(tmp_path, entry)
    study = studies.study_from_protocols(REPOSITORY, [path])
    (found,) = study.protocols
    assert not study.smoke and found.path == path and len(found.sha256) == 64
    (coco,) = study.profiles
    assert coco.directory == REPOSITORY / "runs/paper-l6-r22/coco"
    assert coco.entry("pcmnet").arms == ("sync", "repair")  # the record's arms
    assert coco.entry("pcmnet").audit_arms == (
        "sync",
        "pcmnet",
        "repair",
    )  # the profile's


def test_a_profile_that_no_longer_matches_the_record_is_refused(
    tmp_path: Path, entry: dict
) -> None:
    path = record(tmp_path, entry | {"windows": 12, "precision": "fp32"})
    with pytest.raises(ProfileChangedError) as caught:
        studies.study_from_protocols(REPOSITORY, [path])
    assert caught.value.differing == ["precision", "windows"]


def test_a_record_of_another_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps({"schema": "protocol-v0", "profiles": {}}))
    with pytest.raises(BadInputError, match="protocol-v0"):
        studies.study_from_protocols(REPOSITORY, [path])


def second_record(
    tmp_path: Path, entry: dict, arms: list[str], study_id: str = "paper-l6-r22"
) -> Path:
    """A second record of the study: the profile of the controls trains ``arms`` in the same run
    tree and with the same captioner as configs/coco.toml."""
    path = tmp_path / "protocol-controls.json"
    path.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "study_id": study_id,
                "profiles": {"configs/coco-controls.toml": entry | {"arms": arms}},
            }
        )
    )
    return path


def test_two_records_make_one_view_of_the_captioner_whose_arms_are_the_union(
    tmp_path: Path, entry: dict
) -> None:
    main, controls = record(tmp_path, entry), second_record(tmp_path, entry, ["repair_one_image"])
    study = studies.study_from_protocols(REPOSITORY, [main, controls])
    assert [item.path for item in study.protocols] == [main, controls]
    (coco,) = study.profiles
    (pcmnet,) = coco.captioners
    assert pcmnet.arms == ("sync", "repair", "repair_one_image")
    # each arm knows the profile and the record that lists it
    first, second = (item.sha256 for item in study.protocols)
    assert first != second
    assert [(item.arm, item.profile, item.protocol_sha256) for item in pcmnet.records] == [
        ("sync", "configs/coco.toml", first),
        ("repair", "configs/coco.toml", first),
        ("repair_one_image", "configs/coco-controls.toml", second),
    ]
    assert pcmnet.record("repair_one_image").protocol_sha256 == second
    assert coco.arms() == ("sync", "repair", "repair_one_image")


def test_arms_of_two_records_must_be_disjoint(tmp_path: Path, entry: dict) -> None:
    main = record(tmp_path, entry)
    with pytest.raises(BadInputError, match=r"trains the arms \['repair'\]") as caught:
        studies.study_from_protocols(REPOSITORY, [main, second_record(tmp_path, entry, ["repair"])])
    assert "disjoint" in str(caught.value)


def test_two_records_of_two_studies_are_refused(tmp_path: Path, entry: dict) -> None:
    main = record(tmp_path, entry)
    other = second_record(tmp_path, entry, ["repair_one_image"], study_id="another-study")
    with pytest.raises(BadInputError, match="another-study"):
        studies.study_from_protocols(REPOSITORY, [main, other])


def test_profiles_of_one_captioner_in_one_run_must_agree_on_seeds_and_windows(
    tmp_path: Path, entry: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = record(tmp_path, entry)
    controls = second_record(tmp_path, entry, ["repair_one_image"])
    real = studies.captioner_entry

    def another_window(config, profile, arms, digest):
        found = real(config, profile, arms, digest)
        return (
            found if profile == "configs/coco.toml" else replace(found, windows=found.windows + 1)
        )

    monkeypatch.setattr(studies, "captioner_entry", another_window)
    with pytest.raises(BadInputError, match="other windows"):
        studies.study_from_protocols(REPOSITORY, [main, controls])
