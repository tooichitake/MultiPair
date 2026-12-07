"""`profile_validation.validate` and the profile checks of the loader: arms, audit, seeds."""

from __future__ import annotations

from pathlib import Path

import pytest

from caption_curation.config import Config, load_config, profile_files
from caption_curation.profile_validation import validate
from fakes.profiles import changed, coco


@pytest.mark.parametrize(
    ("section", "field", "value", "where"),
    [
        ("training", "methods", ("sync", "no_such_arm"), "[training] methods"),
        ("audit", "arms", ("no_such_arm",), "[audit] arms"),
    ],
)
def test_validate_names_the_setting_with_an_unregistered_method(
    section: str, field: str, value: object, where: str
) -> None:
    config = changed(coco(), section, **{field: value})
    with pytest.raises(ValueError, match=r"unregistered methods \['no_such_arm'\]") as error:
        validate(config)
    assert where in str(error.value)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"control": "no_such_arm"}, r"\[audit\] control names unregistered"),
        ({"sample_pairs": 0}, "sample_pairs must be positive"),
        ({"render_pairs": -5}, "render_pairs must be positive"),
        ({"human_sample_pairs": 99_999}, "human_sample_pairs must lie in"),
        ({"human_render_pairs": -1}, "human_render_pairs must lie in"),
        ({"sample_pairs": 100, "human_sample_pairs": 101}, "human_sample_pairs must lie in"),
    ],
)
def test_validate_rejects_an_audit_that_would_fail_in_stage_07(fields: dict, message: str) -> None:
    """The audit is the last stage of an arm: a bad setting must stop at load, not after the
    training and the test."""
    with pytest.raises(ValueError, match=message):
        validate(changed(coco(), "audit", **fields))
    validate(changed(coco(), "audit", human_sample_pairs=0, human_render_pairs=0))


def test_validate_rejects_repeated_arms() -> None:
    with pytest.raises(ValueError, match="twice"):
        validate(changed(coco(), "training", methods=("sync", "sync")))
    with pytest.raises(ValueError, match="twice"):
        validate(changed(coco(), "audit", arms=("sync", "sync")))


def test_the_audited_arms_are_trained_by_the_profile() -> None:
    """A profile that changes ``[training] methods`` restates ``[audit] arms``: an arm the profile
    does not train has no pairs to audit."""
    validate(changed(coco(), "audit", arms=("sync",)))
    validate(changed(coco(), "audit", arms=()))
    with pytest.raises(ValueError, match=r"does not train.*restates arms"):
        validate(changed(changed(coco(), "training", methods=("sync",)), "audit", arms=("pcmnet",)))


def test_the_baselines_are_audited_before_the_arms_that_are_compared_with_them() -> None:
    """The position in ``[audit] arms`` decides what an arm is compared with: an order that would
    silently drop the main arm's comparison with the PCM-Net data is refused at load."""
    methods = ("sync", "pcmnet", "repair", "repair_no_render")
    config = changed(coco(), "training", methods=methods)
    for arms in (
        ("sync", "pcmnet", "repair"),
        ("pcmnet", "sync", "repair", "repair_no_render"),
        ("repair",),
        ("pcmnet",),
    ):
        validate(changed(config, "audit", arms=arms))
    with pytest.raises(ValueError, match=r"baselines .* come first") as error:
        validate(changed(config, "audit", arms=("sync", "repair", "pcmnet")))
    message = str(error.value)
    assert "[audit] arms" in message and str(config.path) in message
    assert "'repair' before the baseline 'pcmnet'" in message
    assert "['sync', 'pcmnet', 'repair']" in message  # the order to write
    with pytest.raises(ValueError, match="before the baseline 'sync'"):
        validate(changed(config, "audit", arms=("repair_no_render", "repair", "sync")))


def test_bad_seeds_are_refused_when_the_section_is_built() -> None:
    for seeds in ((1, 1), (), (-1,)):
        with pytest.raises(ValueError, match="seeds must be distinct nonnegative"):
            changed(coco(), "training", seeds=seeds)


def test_a_profile_that_extends_itself_through_a_cycle_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "a.toml").write_text('extends = "b.toml"\n', encoding="utf-8")
    (tmp_path / "b.toml").write_text('extends = "a.toml"\n', encoding="utf-8")
    (tmp_path / "self.toml").write_text('extends = "self.toml"\n', encoding="utf-8")
    for name in ("a.toml", "self.toml"):
        with pytest.raises(ValueError, match="extends cycle"):
            load_config(tmp_path / name)


@pytest.mark.parametrize("windows", [0, -3])
def test_validate_rejects_a_nonpositive_window_count(windows: int) -> None:
    with pytest.raises(ValueError, match="windows must be a positive integer"):
        validate(changed(coco(), "training", windows=windows))
    validate(changed(coco(), "training", windows=14))  # a 14-window count


def test_the_metrics_contain_the_metric_the_windows_are_chosen_by() -> None:
    validate(changed(coco(), "evaluation", metrics=("Bleu_4", "CIDEr")))
    with pytest.raises(ValueError, match="metrics must contain CIDEr"):
        validate(changed(coco(), "evaluation", metrics=("Bleu_4", "METEOR")))


def test_the_benchmarks_default_to_the_own_one_and_are_checked() -> None:
    assert Config().evaluation.benchmarks == ("coco",)
    validate(changed(coco(), "evaluation", benchmarks=("coco", "flickr30k", "nocaps")))
    with pytest.raises(ValueError, match="at least the source's own benchmark"):
        validate(changed(coco(), "evaluation", benchmarks=()))
    with pytest.raises(ValueError, match=r"unregistered benchmarks \['cifar'\]"):
        validate(changed(coco(), "evaluation", benchmarks=("coco", "cifar")))
    with pytest.raises(ValueError, match="lists a benchmark twice"):
        validate(changed(coco(), "evaluation", benchmarks=("coco", "coco")))
    # the first benchmark is the source's own and needs a Karpathy validation split
    own = changed(flickr30k(), "evaluation", benchmarks=("flickr30k", "coco"))
    assert own.own_benchmark == "flickr30k"
    validate(own)
    with pytest.raises(ValueError, match="has no Karpathy validation split"):
        validate(changed(coco(), "evaluation", benchmarks=("nocaps",)))


def flickr30k() -> Config:
    """The COCO profile as a Flickr30k source (the names of the source and its released pool)."""
    return changed(coco(), "source", name="flickr30k")


def test_a_released_pool_trains_on_the_source_the_benchmarks_name_first() -> None:
    """The order of ``[evaluation] benchmarks`` must not choose the training data: a Flickr30k
    source whose list starts with COCO would prepare the 542,401 COCO captions in the Flickr30k run
    tree and render them into its bank."""
    probe = changed(flickr30k(), "evaluation", benchmarks=("coco", "flickr30k"))
    with pytest.raises(ValueError, match=r"starts with 'coco'.*\[source\] name is 'flickr30k'"):
        validate(probe)
    with pytest.raises(ValueError, match=r"starts with 'flickr30k'.*\[source\] name is 'coco'"):
        validate(changed(coco(), "evaluation", benchmarks=("flickr30k", "coco")))
    validate(changed(flickr30k(), "evaluation", benchmarks=("flickr30k", "nocaps")))


def test_a_generated_pool_has_no_benchmark_of_its_own_to_match() -> None:
    """CC3M and SS1M draw their pictures; any benchmark with a Karpathy split can be the own one."""
    generated = changed(changed(coco(), "source", name="cc3m"), "source", pool="generated")
    validate(generated)
    validate(changed(generated, "evaluation", benchmarks=("flickr30k", "coco")))


def test_the_files_of_a_profile_are_the_profile_and_its_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "base.toml").write_text("[training]\nwindows = 4\n", encoding="utf-8")
    (tmp_path / "middle.toml").write_text('extends = "base.toml"\n', encoding="utf-8")
    (tmp_path / "leaf.toml").write_text('extends = "middle.toml"\n', encoding="utf-8")
    (tmp_path / "a.toml").write_text('extends = "b.toml"\n', encoding="utf-8")
    (tmp_path / "b.toml").write_text('extends = "a.toml"\n', encoding="utf-8")
    expected = [(tmp_path / name).resolve() for name in ("leaf.toml", "middle.toml", "base.toml")]
    assert profile_files(tmp_path / "leaf.toml") == expected
    assert profile_files(tmp_path / "base.toml") == expected[2:]
    assert len(profile_files(tmp_path / "a.toml")) == 2  # a cycle ends the walk


def test_a_smoke_profile_names_a_run_tree_of_its_own() -> None:
    """A smoke profile without ``[experiment] run`` (or with the source's name) would write its
    two-window fits into the run tree of the formal profile of its source."""
    smoke = changed(coco(), "experiment", smoke=True)
    for run in ("", "coco"):
        with pytest.raises(ValueError, match=r"smoke = true needs \[experiment\] run"):
            validate(changed(smoke, "experiment", run=run))
    validate(changed(smoke, "experiment", run="coco-smoke"))
    validate(changed(coco(), "experiment", run=""))  # a formal profile needs none
