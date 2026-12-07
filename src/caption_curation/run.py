"""Command-line runner: ``python -m caption_curation.run --config configs/coco.toml --method ARM``.

One command runs the whole flow of an arm. The source stages (prepare, features_assignment and,
for the arms that need it, selection) come first, each once and shared by every arm; then, arm
by arm in the order given, the arm's own stages: pairing, training and evaluation. Without
``--method`` the arms are the configured ``[training] methods``. The audit is a stage of the
source, not of an arm: it rates the arms of ``[audit] arms`` together once all of them are
evaluated, so a plan ends with it only when it names every one of those arms; otherwise it is
run with ``--stage audit`` once the arms are evaluated. A step whose receipt is complete is
skipped; an interrupted one continues from its durable state with ``--resume``.
``--engine notebook`` (default) executes the stage notebook
(``notebooks/NN_stage.ipynb``, see ``notebook_runner``) with injected parameters and saves the
executed copy in the stage directory; ``--engine python`` calls the same stage function directly.
Both use the current interpreter and the project root as working
directory; no Research Toolkit or plugin is needed.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
from importlib import import_module

from .config import Config
from .context import RunContext, load_project_config, run_command, stage_complete
from .notebook_runner import run_notebook
from .registry import METHOD_NAMES, STAGE_AUDIT, STAGES, method_spec, stage_spec
from .utils.env import project_root
from .utils.event_log import FORMAT

logger = logging.getLogger("caption_curation.run")

Step = tuple[str, str | None]  # (stage, method); method is None for a source stage


def stage_function(stage: str) -> Callable[[RunContext], dict]:
    return import_module(f".stages.{stage}", __package__).run


def run_python(ctx: RunContext) -> dict:
    with ctx.session():
        return stage_function(ctx.stage)(ctx)


def plan(config: Config, methods: Sequence[str] | None = None) -> list[Step]:
    """The (stage, method) steps that run the arms, arm by arm; source stages come first, once.
    The audit (a source stage that needs every audited arm evaluated) comes last, and only when
    the plan trains every arm of ``[audit] arms``."""
    arms = list(dict.fromkeys(methods or config.training.methods))
    needed = {stage for arm in arms for stage in method_spec(arm).stages}
    steps: list[Step] = [
        (spec.name, None) for spec in STAGES if spec.scope == "source" and spec.name in needed
    ]
    for arm in arms:
        steps += [
            (spec.name, arm)
            for spec in STAGES
            if spec.scope == "arm" and spec.name in method_spec(arm).stages
        ]
    if config.audit.arms and set(config.audit.arms) <= set(arms):
        steps.append((STAGE_AUDIT, None))
    return steps


def invalid_step(stage: str, method: str | None) -> str | None:
    """Why a requested step can never run, checked before any receipt is written (the plan never
    produces such a step; ``--stage`` with ``--method`` can name one)."""
    if method is not None and stage not in method_spec(method).stages:
        return f"{method} has no {stage} step (its steps: {', '.join(method_spec(method).stages)})"
    return None


def preflight(ctx: RunContext) -> None:
    """The stage's own checks of what it needs (``preflight`` in the stage module, if it has one),
    before the invocation's receipt exists: a refused start leaves nothing behind."""
    check = getattr(import_module(f".stages.{ctx.stage}", __package__), "preflight", None)
    if check is not None:
        check(ctx)


def explicit_steps(stage: str, methods: Sequence[str] | None) -> list[Step]:
    """The steps of ``--stage``: a source stage once, an arm stage once per arm."""
    if stage_spec(stage).scope == "source":
        return [(stage, None)]
    return [(stage, method) for method in dict.fromkeys(methods or ())]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=[spec.name for spec in STAGES])
    parser.add_argument(
        "--method",
        action="append",
        choices=METHOD_NAMES,
        help="arm(s) to run, in order; default: [training] methods",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an unfinished step; with --stage, also rerun a finished one "
        "(the default plan skips finished steps)",
    )
    parser.add_argument("--engine", choices=("notebook", "python"), default="notebook")
    parser.add_argument("--dry-run", action="store_true", help="print the planned steps and stop")
    return parser


def _label(stage: str, method: str | None) -> str:
    return stage + (f" ({method})" if method else "")


def run_step(ctx: RunContext, *, engine: str) -> None:
    preflight(ctx)  # before the engine starts the invocation: a refusal leaves no receipt
    logger.info("Running %s with the %s engine", _label(ctx.stage, ctx.method), engine)
    if engine == "python":
        run_python(ctx)
        return
    try:
        run_notebook(ctx)
    except Exception as error:
        ctx.fail_unfinished(error)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=FORMAT)
    root = project_root()
    os.chdir(root)
    config = load_project_config(args.config, root)
    steps = explicit_steps(args.stage, args.method) if args.stage else plan(config, args.method)
    if args.stage and not steps:
        parser.error(
            f"stage {args.stage} runs once per arm: " + run_command(args.config, args.stage, "ARM")
        )
    for stage, method in steps:
        problem = invalid_step(stage, method)
        if problem:
            parser.error(f"{_label(stage, method)}: {problem}")
    if args.dry_run:
        for stage, method in steps:
            print(  # noqa: T201  (the dry run lists the notebooks on stdout)
                stage_spec(stage).notebook + (f" --method {method}" if method else "")
            )
        return 0
    for stage, method in steps:
        ctx = RunContext(root, config, stage, method, resume=args.resume)
        if stage_complete(ctx.output) and not args.stage:
            logger.info("%s is complete; skipped", _label(stage, method))
            continue
        ctx.previous_attempt()  # refuse here, so a refused start never marks a receipt failed
        run_step(ctx, engine=args.engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
