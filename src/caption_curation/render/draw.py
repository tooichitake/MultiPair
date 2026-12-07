"""Drawing renders: the request and seed of a caption, and the FLUX runner in a child process.

A render is made as the 542,401 COCO renders were: the caption text as the prompt, no
reference image, request key ``<caption_row>:1``, attempt 0, and the seed of
``generation.request.attempt_seed`` (a digest of the caption id, the caption text, the attempt
policy, the base seed and the model revision). The same caption therefore always gives the same
request and seed, in whichever stage or process and whichever other captions are drawn with it.
The SD1.4 redraw arm (``repair_sd14``) makes the same request under the SD1.4 recipe and
the seed stream of ``[redraw]`` (``render_generation(config, "sd14")``).

The generator runs in a spawned child per call (``runner_generate(..., isolated=True)``): a
compiled FLUX pipeline keeps its weights referenced by the compile caches, so only the end of the
process returns the GPU memory before an encoder loads, and the child ends with its parent.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import FLUX_4B, RENDERERS, SD_14, Config
from ..generation.recipes import GenerationExecutionOptions, GenerationSettings
from ..generation.request import attempt_seed
from ..generation.runner import GenerationRequest, generate_images
from ..utils import env

GenerateFn = Callable[[list[GenerationRequest], Path], list[dict[str, Any]]]


# ---- the request of a caption ----------------------------------------------------------------


def render_request(caption_row: int, caption_id: str, text: str) -> GenerationRequest:
    """The request of the render of one caption: its text as prompt, attempt 0, no reference."""
    return GenerationRequest(
        key=f"{caption_row}:1",
        caption_id=caption_id,
        caption=text,
        prompt=text,
        attempt=0,
        reference="",
    )


def render_seed(settings: GenerationSettings, caption_id: str, text: str) -> int:
    """The seed the runner gives ``render_request`` under ``settings`` (the ledger's formula)."""
    return attempt_seed(
        caption_id,
        text,
        phase=settings.attempt_policy,
        base_seed=settings.base_seed,
        model_revision=settings.model_revision,
        attempt_index=0,
    )


def render_generation(
    config: Config, renderer: str = FLUX_4B
) -> tuple[GenerationSettings, GenerationExecutionOptions]:
    """The settings and execution options of the renders of ``renderer``, validated; the effective
    settings of a call are ``execution.effective_settings(settings)``.

    ``flux4b``: ``[render]`` and ``[render_execution]``. ``sd14`` (the redraw of the
    SD1.4 redraw arm): the SD1.4 pool recipe (``[sd_pool]``, ``[sd_pool_execution]``) with one
    attempt per caption (a redraw is a request like a render) and the seed stream of
    ``[redraw] base_seed``, so that no redraw repeats a picture of the pool."""
    if renderer == FLUX_4B:
        settings = GenerationSettings.from_config(config.render.generation_config())
        execution = GenerationExecutionOptions.from_config(config.render_execution)
    elif renderer == SD_14:
        pool = dataclasses.replace(
            config.sd_pool, base_seed=config.redraw.base_seed, max_attempts_per_caption=1
        )
        settings = GenerationSettings.from_config(pool, attempt_policy="initial")
        execution = GenerationExecutionOptions.from_config(config.sd_pool_execution)
    else:
        raise ValueError(f"Unknown renderer {renderer!r}; choose from {RENDERERS}")
    execution.validate(execution.effective_settings(settings))
    return settings, execution


# ---- the generator in a child process --------------------------------------------------------


def _generate_rows(requests: list[GenerationRequest], directory: Path, options: dict) -> list:
    """One row per issued slot of a ``generate_images`` call (module level: runs in a child
    process, which gets the environment's compilers for torch.compile)."""
    from ..utils.event_log import quiet_third_party

    os.environ.update(env.toolchain_environment())
    quiet_third_party(import_libraries=True)  # no weight-loading bars or known library warnings
    return list(generate_images(requests, directory, **options).rows)


def _child_main(
    connection: Any, requests: list[GenerationRequest], directory: Path, options: dict
) -> None:
    """Entry of the isolated child: the child ends with its parent (a killed parent must not leave
    a FLUX run writing into the ledger), and sends back the rows or the error."""
    _die_with_parent()
    try:
        connection.send(("rows", _generate_rows(requests, directory, options)))
    except BaseException as error:  # reported to the parent, which raises it there
        try:
            connection.send(("error", error))
        except Exception:  # the error itself cannot be pickled
            connection.send(("error", RuntimeError(f"{type(error).__name__}: {error}")))
    finally:
        connection.close()


def _die_with_parent() -> None:
    """Linux: SIGKILL this process when its parent dies (no effect elsewhere)."""
    import ctypes
    import signal

    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        return
    if os.getppid() == 1:  # the parent was already gone before the call took effect
        os._exit(1)


def _run_isolated(requests: list[GenerationRequest], directory: Path, options: dict) -> list:
    """``_generate_rows`` in a fresh spawned process. An interrupt of the parent (Ctrl-C, the
    memory watchdog) stops the child at once, and the child ends with a killed parent."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child_main, args=(sender, requests, directory, options))
    process.start()
    sender.close()
    try:
        # Polling returns to Python between waits, so a pending interrupt is raised within a second
        # (a blocking read would only see it when the whole call is over).
        while not receiver.poll(1.0):
            if not process.is_alive() and not receiver.poll():
                raise RuntimeError(
                    f"The generation process ended with exit code {process.exitcode}"
                )
        kind, value = receiver.recv()
    finally:
        if process.is_alive():
            process.kill()
        process.join()
        receiver.close()
    if kind == "error":
        raise value
    return value


def runner_generate(
    settings: GenerationSettings,
    execution: GenerationExecutionOptions,
    *,
    root: Path | str,
    cache_dir: Path | str,
    pipeline_factory: Callable[..., Any] | None = None,
    min_free_bytes: int = 0,
    backing_mount: str = "auto",
    isolated: bool = False,
) -> GenerateFn:
    """A ``generate`` callable over ``generate_images`` (loads FLUX per call, frees it after;
    ``generate_images`` resumes from its own records).

    The execution options carry the 4B transformer file (``transformer_repo``, ``..._revision``,
    ``..._file``), so the child process needs no registration of the model.

    ``isolated`` runs every call in a fresh spawned process: a compiled FLUX pipeline keeps its
    weights referenced by the compile caches, so only the end of the process returns the GPU
    memory before an encoder loads.
    """
    if isolated and pipeline_factory is not None:
        raise ValueError("An isolated generator loads its own pipeline; drop pipeline_factory")
    options = {
        "settings": settings,
        "execution": execution,
        "root": root,
        "cache_dir": cache_dir,
        "pipeline_factory": pipeline_factory,
        "min_free_bytes": min_free_bytes,
        "backing_mount": backing_mount,
    }

    def generate(requests: list[GenerationRequest], directory: Path) -> list[dict[str, Any]]:
        if not isolated:
            return _generate_rows(requests, directory, options)
        return _run_isolated(requests, directory, options)

    return generate
