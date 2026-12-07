"""Checks of a source profile against the registry, made when the profile loads.

A profile names registered arms (``[training] methods`` and the audit arms) and registered
benchmarks (``[evaluation] benchmarks``); a bad name or an unusable setting fails here and not in a
stage after the training.
"""

from __future__ import annotations

from collections.abc import Iterable

from .benchmarks import BENCHMARK_NAMES, benchmark_spec
from .config import CaptionerRecipe, Config
from .evaluation.selection import SELECTION_METRIC
from .registry import CAPTIONER_NAMES, METHOD_NAMES, method_spec


def _registered(names: Iterable[str], where: str) -> None:
    unknown = [name for name in names if name not in METHOD_NAMES]
    if unknown:
        raise ValueError(
            f"{where} names unregistered methods {unknown}; registered: {list(METHOD_NAMES)}"
        )


def validate(config: Config) -> None:
    """Fail early on a profile that names unregistered methods or benchmarks."""
    training = config.training
    _registered(training.methods, "[training] methods")
    if len(set(training.methods)) != len(training.methods):
        raise ValueError("[training] methods lists a method twice")
    validate_audit(config)
    validate_smoke_run(config)
    validate_windows(config)
    validate_benchmarks(config)
    validate_metrics(config)
    validate_captioner(config)


def validate_smoke_run(config: Config) -> None:
    """A smoke profile names a run tree of its own (``[experiment] run``, not the source's): its
    stages 01-04 are the formal profile's, but its two-window fits must never land in the formal
    tree, where the formal profile would refuse them."""
    experiment = config.experiment
    if experiment.smoke and experiment.run in ("", config.source.name):
        raise ValueError(
            f"[experiment] smoke = true needs [experiment] run, a name other than the source's "
            f"{config.source.name!r} (got {experiment.run!r}): the smoke fits would be written "
            f"into the run tree of the formal profile"
        )


def validate_windows(config: Config) -> None:
    """Arms are compared at one window count. A profile has one ``[training] windows`` for all its
    arms, so the arms of one profile are equal by construction; the evaluation stage checks the
    stored fits of arms trained under different profiles. The count is a positive integer."""
    windows = config.training.windows
    if type(windows) is not int or windows < 1:
        raise ValueError(f"[training] windows must be a positive integer, got {windows!r}")


def validate_benchmarks(config: Config) -> None:
    """The benchmarks the fits are decoded on (``[evaluation] benchmarks``) are a non-empty list of
    distinct registered names whose first is the source's own benchmark
    (``Config.own_benchmark``), which has a Karpathy release: its validation split is prepared and
    encoded for stage 02 whatever else is decoded. A source with a released pool trains on the
    pool of its own benchmark (COCO on COCO's, Flickr30k on Flickr30k's): the order of the list
    must not choose the training data."""
    benchmarks = tuple(config.evaluation.benchmarks)
    if not benchmarks:
        raise ValueError("[evaluation] benchmarks must name at least the source's own benchmark")
    unknown = [name for name in benchmarks if name not in BENCHMARK_NAMES]
    if unknown:
        raise ValueError(
            f"[evaluation] benchmarks names unregistered benchmarks {unknown}; "
            f"registered: {list(BENCHMARK_NAMES)}"
        )
    if len(set(benchmarks)) != len(benchmarks):
        raise ValueError(f"[evaluation] benchmarks lists a benchmark twice: {benchmarks}")
    own = config.own_benchmark
    if benchmark_spec(own).loader != "karpathy":
        raise ValueError(f"The source's own benchmark {own!r} has no Karpathy validation split")
    if config.source.pool == "released" and own != config.source.name:
        raise ValueError(
            f"[evaluation] benchmarks starts with {own!r}, but [source] name is "
            f"{config.source.name!r} with a released pool: the first benchmark is the source's own "
            f"and must be the source itself; put {config.source.name!r} first"
        )


def validate_metrics(config: Config) -> None:
    """Stage 06 checks the CIDEr it recomputes against the one every window stored, so the metrics
    it scores include it."""
    if SELECTION_METRIC not in config.evaluation.metrics:
        raise ValueError(
            f"[evaluation] metrics must contain {SELECTION_METRIC}, the metric the windows are "
            f"chosen and checked by; got {list(config.evaluation.metrics)}"
        )


def validate_captioner(config: Config) -> None:
    """``[training] captioner`` names a registered captioner whose recipe is a section of the
    configuration, and that section has a setting for every benchmark the profile decodes."""
    name = config.training.captioner
    if name not in CAPTIONER_NAMES:
        raise ValueError(f"[training] captioner must be one of {CAPTIONER_NAMES}, got {name!r}")
    if not isinstance(getattr(config, name, None), CaptionerRecipe):
        raise ValueError(f"[training] captioner {name!r} has no [{name}] recipe section")
    config.captioner_recipe.check_benchmarks(config.evaluation.benchmarks)


def validate_audit(config: Config) -> None:
    """The audit settings, checked at load so that a bad one does not surface in stage 07 after the
    training and the readings: the audited arms are registered, distinct, trained by the profile
    and listed baselines first (the position of an arm decides which arms it is compared with:
    ``AuditConfig.compared_with``), the control is a registered arm, the panel sizes are positive
    and a human panel is no larger than the rated one."""
    audit = config.audit
    _registered(audit.arms, "[audit] arms")
    if len(set(audit.arms)) != len(audit.arms):
        raise ValueError(f"[audit] arms lists an arm twice: {list(audit.arms)}")
    untrained = [arm for arm in audit.arms if arm not in config.training.methods]
    if untrained:
        raise ValueError(
            f"[audit] arms names {untrained}, which [training] methods does not train "
            f"({list(config.training.methods)}); a profile that changes methods restates arms"
        )
    baselines = [arm for arm in audit.arms if method_spec(arm).pairing is None]
    arms = [arm for arm in audit.arms if method_spec(arm).pairing is not None]
    if list(audit.arms) != [*baselines, *arms]:
        raise ValueError(
            f"[audit] arms of {config.path} lists {arms[0]!r} before the baseline "
            f"{baselines[-1]!r}: the arms listed before an arm are the ones its pairs are compared "
            f"with, so the baselines (the arms stage 02 makes) come first; write "
            f"{[*baselines, *arms]}"
        )
    _registered([audit.control], "[audit] control")
    for name in ("sample_pairs", "render_pairs"):
        if getattr(audit, name) < 1:
            raise ValueError(f"[audit] {name} must be positive, got {getattr(audit, name)}")
    for name, rated in (
        ("human_sample_pairs", "sample_pairs"),
        ("human_render_pairs", "render_pairs"),
    ):
        value = getattr(audit, name)
        if value < 0 or value > getattr(audit, rated):
            raise ValueError(
                f"[audit] {name} must lie in [0, {rated} = {getattr(audit, rated)}], got {value}"
            )
