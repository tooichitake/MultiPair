"""``report.read``: the record kinds, the typed errors of a missing or foreign record, and the
hashes of what was read."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caption_curation.report import read
from caption_curation.report.errors import MissingInputError, MissingRecordError, WrongProtocolError
from caption_curation.report.read import KINDS, Records, number
from caption_curation.report.study import Study
from caption_curation.utils.integrity import sha256_file

ALLOWED = {"captioner", "arm", "seed", "domain", "dataset", "split", "method", "window"}


def test_every_kind_is_a_path_below_a_run_with_known_fields() -> None:
    import re

    for name, kind in KINDS.items():
        assert set(re.findall(r"{(\w+)}", kind.template)) <= ALLOWED, name
        assert kind.parse in ("json", "jsonl", "csv", "npz", "shards"), name
        assert not kind.template.startswith("/"), name


def test_a_jsonl_record_can_be_streamed_row_by_row_and_its_hash_is_kept(
    written: tuple[Path, Study], records: Records
) -> None:
    _, study = written
    profile = study.profile("coco")
    stream = records.stream(profile, "captions")
    first = next(stream)
    path = profile.directory / "01_prepare/tables/captions.jsonl"
    assert first == json.loads(path.read_text().splitlines()[0])
    assert sum(1 for _ in stream) == len(path.read_text().splitlines()) - 1
    assert records.reads[records._name(path)] == sha256_file(path)


def test_the_shards_of_a_record_are_read_in_order_and_each_hash_is_kept(
    written: tuple[Path, Study], records: Records
) -> None:
    _, study = written
    profile = study.profile("coco")
    found = list(records.shards(profile, "judge_records"))
    directory = profile.directory / "07_audit/judge/records"
    paths = sorted(directory.glob("part-*.jsonl"))
    expected = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    assert found == expected and len(found) > 0
    assert all(records.reads[records._name(path)] == sha256_file(path) for path in paths)
    with pytest.raises(MissingRecordError, match="--stage audit"):
        list(records.shards(study.profile("flickr30k"), "judge_records"))


def test_cells_of_a_csv_are_numbers_or_text_or_none() -> None:
    assert number("12") == 12 and isinstance(number("12"), int)
    assert number("1e-09") == 1e-9 and number("0.5") == 0.5
    assert number("mean") == "mean" and number("") is None and number("-3") == -3


def test_a_record_is_read_and_its_hash_is_kept(written: tuple[Path, Study], records: Records):
    root, study = written
    profile = study.profile("coco")
    rows = records.get(profile, "readings", captioner="pcmnet", arm="sync")
    path = profile.directory / "06_evaluation/pcmnet/sync/readings.csv"
    assert rows[0]["arm"] == "sync" and {"seed", "domain", "metric", "value"} <= set(rows[0])
    name = path.relative_to(root).as_posix()
    assert records.reads[name] == sha256_file(path)


def test_the_files_an_output_read_are_collected_even_when_an_earlier_output_read_them(
    written: tuple[Path, Study], records: Records
) -> None:
    profile = written[1].profile("coco")
    with records.collecting() as first:
        records.get(profile, "windows", captioner="pcmnet", arm="sync")
    with records.collecting() as second:
        records.get(profile, "windows", captioner="pcmnet", arm="sync")
    assert first == second and first.kinds == {"windows"}
    assert [name.rsplit("/", 1)[1] for name in first.files] == ["receipt.json", "windows.csv"]


def test_a_feature_store_is_named_by_its_index_and_read_through_memory_maps(
    written: tuple[Path, Study], records: Records
) -> None:
    root, study = written
    profile = study.profile("coco")
    with records.collecting() as seen:
        store = records.feature_store(profile, "arm_features", arm="repair")
    index = profile.directory / "04_pairing/repair/features/index.json"
    assert records.reads[index.relative_to(root).as_posix()] == sha256_file(index)
    assert seen.kinds == {"arm_features"}
    hashed = [name for name in records.reads if name.endswith(".npy")]
    assert [name.rsplit("/", 1)[1] for name in hashed] == ["row_map.npy"]  # the arrays are not
    assert store["siglip_image"].shape[1] == 8
    assert isinstance(store["siglip_image"][0:1], np.ndarray)


def test_a_missing_record_names_its_stage_and_the_command_that_writes_it(fresh) -> None:
    _, study, inputs = fresh()
    profile = study.profile("coco")
    (profile.directory / "06_evaluation/pcmnet/sync/readings.csv").unlink()
    with pytest.raises(MissingRecordError) as caught:
        Records(study, inputs).get(profile, "readings", captioner="pcmnet", arm="sync")
    assert caught.value.stage == "evaluation"
    assert "--config configs/coco-pcmnet.toml --method sync --stage evaluation" in str(caught.value)


def test_a_source_stage_record_is_made_without_naming_an_arm(fresh) -> None:
    _, study, inputs = fresh()
    profile = study.profile("coco")
    (profile.directory / "03_selection/summary.json").unlink()
    with pytest.raises(MissingRecordError) as caught:
        Records(study, inputs).get(profile, "selection_summary")
    assert "--method" not in caught.value.command and "--stage selection" in caught.value.command


def test_a_record_written_under_another_protocol_is_refused(fresh) -> None:
    _, study, inputs = fresh(smoke=False)
    profile = study.profile("coco")
    path = profile.directory / "06_evaluation/pcmnet/sync/summary.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps(record | {"protocol_sha256": "x" * 64}))
    with pytest.raises(WrongProtocolError) as caught:
        Records(study, inputs).get(profile, "evaluation_summary", captioner="pcmnet", arm="sync")
    assert "x" * 64 in str(caught.value) and "Repair" in str(caught.value)


def test_a_smoke_study_reads_records_without_a_protocol_hash(written, records: Records) -> None:
    profile = written[1].profile("coco")
    summary = records.get(profile, "evaluation_summary", captioner="pcmnet", arm="sync")
    assert summary["protocol_sha256"] is None


def test_an_input_that_is_not_there_is_named(fresh, tmp_path: Path) -> None:
    _, study, _ = fresh()
    with pytest.raises(MissingInputError):
        Records(study, tmp_path / "empty").input_file("literature.csv", what="published numbers")
    with pytest.raises(MissingInputError, match="no --inputs folder"):
        Records(study, None).input_file("literature.csv", what="published numbers")


def test_the_command_of_a_stage_is_the_runners() -> None:
    assert read.command("configs/coco.toml", "pairing", "repair") == (
        "python -m caption_curation.run --config configs/coco.toml --method repair "
        "--stage pairing --resume"
    )
    assert "--method" not in read.command("configs/coco.toml", "prepare")
