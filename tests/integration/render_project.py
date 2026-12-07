"""The constants and helpers of the render-arm tests on the tiny project: the arms and their
shares, the tiny version of ``[selection]``/``[render]``, the names of the fake renders and the
readers of what the arms wrote. The fixtures that use them are in ``conftest.py``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from caption_curation import registry
from caption_curation import run as runner
from caption_curation.config import load_config
from caption_curation.data.pairs import Pairs
from caption_curation.render.bank import RenderBank
from caption_curation.render.encode import open_bank
from integration.tiny_project import CONFIG, Tiny

MAIN, NO_RENDERS, RANDOM = "repair", "repair_no_render", "repair_random"
ARGMAX, NO_PRICE = "repair_argmax", "repair_no_reuse"
FULL, REDRAW = "repair_all", "repair_sd14"
RELATED1, RELATED2, ONE_IMAGE = "repair_related1", "repair_related2", "repair_one_image"
PILOT, RENDERS = 8, 16  # [selection] pilot_size and the render set of share 0.25 of 64 captions
# The arms cannot run on 64 captions with the share of the main recipe: 40 % of 64 is 25 renders and
# the project's pilot is 8, so the tests run the 40 % arms in-process at the share 0.25, which is
# 16 renders (``arms_that_fit``); every other part of their recipes (selector, pilot, renderer,
# title) is the registered one. The 100 % arm needs no scaling: it renders all 64 captions.
TINY_SHARE = 0.25
TINY_SHARES = {0.40: TINY_SHARE}  # the registered share -> this project's
REAL_METHODS = registry.METHODS  # the registered recipes, before any test replaces two of them

# The tiny version of [selection]/[render]: a pilot of 8 and a quarter of the captions rendered,
# the k-means and PCA shrunk to the data, renders committed in chunks of 6, and the R2 gate opened
# (the fake renders carry no signal about the gain; the gate itself is tested below). SynC keeps
# half of the 64 pairs (``keep_ratio``), so that the first flow's kept count is reachable.
PROFILE = """
[selection]
pilot_size = 8
num_clusters = 4
num_components = 3
typicality_sample = 64
kmeans_batch_size = 32
kmeans_max_iter = 10
chunk_rows = 32
min_r2 = -100.0

[render]
chunk_size = 6
"""


def render_name(request, slot) -> str:
    return f"render-{request.key.split(':')[0]}.jpg"


def redraw_name(request, slot) -> str:
    return f"redraw-{request.key.split(':')[0]}.jpg"


def use_arms(monkeypatch: pytest.MonkeyPatch, methods: tuple) -> None:
    """Make ``methods`` the registered arms of this process: the tuple and the table
    ``method_spec`` looks the arms up in."""
    monkeypatch.setattr(registry, "METHODS", methods)
    monkeypatch.setattr(registry, "_METHODS", {spec.name: spec for spec in methods})


def arms_that_fit(shares: dict[str, float] | None = None) -> tuple:
    """The registered arms with the shares of their recipes scaled to the 64-caption project
    (``TINY_SHARES``); ``shares`` names the arms that get another share."""
    shares = shares or {}
    arms = []
    for spec in REAL_METHODS:
        if spec.pairing is not None and spec.pairing.renders:
            registered = spec.pairing.selection.share
            share = shares.get(spec.name, TINY_SHARES.get(registered, registered))
            selection = replace(spec.pairing.selection, share=share)
            recipe = replace(spec.pairing, selection=selection)
            spec = replace(spec, pairing=recipe)
        arms.append(spec)
    return tuple(arms)


def bank_of(tiny: Tiny, renderer: str = "flux4b") -> RenderBank:
    config = load_config(tiny.root / CONFIG)
    return open_bank(config.render_bank_path(tiny.root, renderer), config.models)


def main_pilot_rows(tiny: Tiny) -> list[int]:
    """The caption rows of the pilot that stage 03 rendered (already in the bank)."""
    return np.load(tiny.stage("03_selection") / "pilot/rows.npy").tolist()


def pairs_of(tiny: Tiny, arm: str) -> Pairs:
    return Pairs.load(tiny.stage("04_pairing", arm) / "pairs.npz")


def steps_of(arm: str) -> list[tuple[str, str | None]]:
    return runner.plan(load_config(Path(CONFIG)), [arm])
