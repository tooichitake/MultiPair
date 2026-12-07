"""The single definition of the stages and arms of the study.

The runner, the notebooks and the stage functions read their lists from here; a source profile only
names which registered arms it trains (``[training] methods``). Nothing here runs science.

An arm is a *method* in code and on the command line (``--method``) and an arm in prose. The three
baselines ``pcmnet``, ``sync`` and ``flow`` are made by stage 02. Every other arm is a recipe
(``recipes.PairingRecipe``): the main method with exactly one component changed, so that each arm
answers one question of the paper. Ids are labels; figures and tables show the ``title``.

The captioners (``CAPTIONERS``) are registered here too: stages 05 and 06 reach one only through
``captioner_stage``.
"""

from __future__ import annotations

import importlib
import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .config import FLUX_4B, SD_14, Config
from .config.scopes import RECIPE_SECTIONS
from .pairing.construction import (
    ARGMAX,
    MULTI_IMAGE,
    MULTI_IMAGE_NO_REUSE,
    NUM_OTHER_PICTURES,
    ONE_IMAGE,
    Construction,
)
from .recipes import PairingRecipe, SelectionRecipe

if TYPE_CHECKING:
    from .stages.captioner import CaptionerStage

Loss = Literal[
    "sync_siglip", "pcmnet_clip"
]  # the pair loss weights of ``training.pcmnet_loss_weights``


@dataclass(frozen=True)
class StageSpec:
    """One notebook stage. ``scope`` is source (once per source) or arm (once per arm);
    ``per_captioner`` marks the stages whose outputs depend on the captioner of the profile, and
    ``shared`` the stages 01-04, whose outputs the profiles of both captioners of a source read:
    their receipt carries ``Config.shared_identity``, the others ``Config.identity``."""

    name: str
    number: int
    scope: str = "source"
    per_captioner: bool = False
    shared: bool = False

    def __post_init__(self) -> None:
        if self.scope not in ("source", "arm"):
            raise ValueError(f"{self.name}: scope is source or arm, got {self.scope!r}")
        if self.shared and self.per_captioner:
            raise ValueError(f"{self.name}: a stage is shared or per captioner, not both")

    @property
    def notebook(self) -> str:
        return f"{self.number:02d}_{self.name}"


@dataclass(frozen=True)
class CaptionerSpec:
    """A registered captioner: ``name`` is also the name of its ``Config`` section (``[pcmnet]``,
    ``[viecap]``) and the value of ``[training] captioner``; ``module`` holds its stage object
    (``STAGE``, imported lazily); ``title`` is its display name."""

    name: str
    module: str
    title: str


def _spec(name: str) -> CaptionerSpec:
    """The captioner of the recipe section ``name``: its stage is the module
    ``stages/captioner_<name>.py`` and its title the one its recipe class carries."""
    recipe = typing.get_type_hints(Config)[name]
    return CaptionerSpec(name, f"{__package__}.stages.captioner_{name}", recipe.title)


CAPTIONERS = tuple(_spec(name) for name in RECIPE_SECTIONS)
CAPTIONER_NAMES = RECIPE_SECTIONS

STAGE_SELECTION = "selection"
STAGE_PAIRING = "pairing"
STAGE_AUDIT = "audit"
BASE_STAGES = ("prepare", "features_assignment")
ARM_STAGES = ("training", "evaluation")

STAGES = (
    # Environment check, captions with decoder tokens, locked Karpathy splits, initial image pool.
    StageSpec("prepare", 1, shared=True),
    # SynC front end, the reuse-penalized convex flow with its knee-selected w, SynC baselines.
    StageSpec("features_assignment", 2, shared=True),
    # The render selector: a pilot of rendered captions, the gain its renders bring, a ridge
    # regression on render-free features and the ranking of every caption.
    StageSpec(STAGE_SELECTION, 3, shared=True),
    # One arm's pairs: the renders it needs, the pool of SD pictures plus renders, the flows.
    StageSpec(STAGE_PAIRING, 4, scope="arm", shared=True),
    # One arm's fits (PCM-Net or SYN-ViECap): the common optimizer-step budget, every
    # benchmark decoded after every window.
    StageSpec("training", 5, scope="arm", per_captioner=True),
    # One arm's readings from the stored windows of its fits: the chosen window of each benchmark,
    # every metric at those windows, and the tables of the arms read so far.
    StageSpec("evaluation", 6, scope="arm", per_captioner=True),
    # Post-hoc audit of the source's refined datasets, once the arms are evaluated: one Q-Judger
    # session rates a sample of every audited arm's pairs; blind human panel export.
    StageSpec(STAGE_AUDIT, 7),
)
STAGE_NAMES = tuple(spec.name for spec in STAGES)
_STAGES = {spec.name: spec for spec in STAGES}


def captioner_stage(config: Config) -> CaptionerStage:
    """The stage object of the captioner the profile trains (``[training] captioner``): the
    ``STAGE`` of its module, imported when first asked for. The only place in the package that
    chooses a captioner by its name."""
    by_name = {spec.name: spec for spec in CAPTIONERS}
    name = config.training.captioner
    if name not in by_name:
        raise ValueError(f"Unknown captioner {name!r}; choose from {CAPTIONER_NAMES}")
    return importlib.import_module(by_name[name].module).STAGE


def stage_spec(name: str) -> StageSpec:
    if name not in _STAGES:
        raise ValueError(f"Unknown stage {name!r}; choose from {STAGE_NAMES}")
    return _STAGES[name]


@dataclass(frozen=True)
class MethodSpec:
    """A registered arm.

    ``loss`` selects the PCM-Net loss weight: ``sync_siglip`` (5 x SigLIP dot of the training pair)
    or ``pcmnet_clip`` (PCM-Net's own CLIP score). ``pairing`` is the recipe of an arm made by
    stage 04; the baselines have none and are made by stage 02. ``title`` is the arm's display
    name in figures, tables and reports ("MultiPair", "SynC"); the id ``name`` is a label for the
    command line and the run directories and never appears in a figure or a table.
    """

    name: str
    loss: Loss = "sync_siglip"
    pairing: PairingRecipe | None = None
    title: str = ""

    @property
    def producer(self) -> str:
        """The stage that writes the arm's pairs."""
        return "features_assignment" if self.pairing is None else STAGE_PAIRING

    @property
    def stages(self) -> tuple[str, ...]:
        return stages_of(self.pairing)

    @property
    def repeats_pairs(self) -> bool:
        """Whether the arm's pairs repeat a (caption, picture) pair: the layout its readers accept
        (``Pairs.validate``). The pairs of stage 02 never do."""
        return self.pairing is not None and self.pairing.repeats_pairs


def pairing_arm(
    name: str,
    selection: SelectionRecipe,
    construction: Construction = MULTI_IMAGE,
    *,
    title: str,
    renderer: str = FLUX_4B,
    other_pictures: int = NUM_OTHER_PICTURES,
) -> MethodSpec:
    """An arm that renders (or pools SD pictures alone) in one line: its id, which captions get a
    render, the construction and keyword-only its display title, its renderer and its number of
    pictures of other captions."""
    recipe = PairingRecipe(
        selection, construction, renderer=renderer, other_pictures=other_pictures
    )
    return MethodSpec(name, pairing=recipe, title=title)


# The shares of the arms that render: 40 % is the share of the main method, 100 % the upper end of
# the budget curve (every caption rendered).
PRIORITY = SelectionRecipe("priority", 0.40)
PRIORITY_ALL = SelectionRecipe("priority", 1.00)
RANDOM = SelectionRecipe("random", 0.40)
NO_RENDERS = SelectionRecipe("none")

# The ids of the two arms the analyses of the selection refer to: the main arm, the method every
# other arm changes one component of, and the arm that renders a seeded uniform set of the same
# size.
MAIN_METHOD = "repair"
RANDOM_METHOD = "repair_random"
# The ids of the two baselines every table of the paper names: the source's own pairs with PCM-Net's
# own loss weight, and SynC's refinement of them (the control of every comparison).
PCMNET_METHOD = "pcmnet"
SYNC_METHOD = "sync"

# The arms of the plan, in the order they are run: the baselines, the method, then the arms that
# change one component of it. The ids are labels; reports use the titles.
METHODS = (
    # Unfiltered original pool with PCM-Net's own CLIP loss weight (SynC's own baseline).
    MethodSpec(PCMNET_METHOD, loss="pcmnet_clip", title="PCM-Net"),
    # SynC: independent argmax, 90% retention.
    MethodSpec(SYNC_METHOD, title="SynC"),
    # Reuse-penalized exact convex flow at the knee-selected w (the first assignment of the
    # render selector's features; trained by no profile).
    MethodSpec("flow", title="Reuse-penalized flow"),
    # The main arm: SD pictures plus the renders of 40 % of the captions served in groups (the
    # pilot, the captions the SD pool serves worst, the long captions); each kept caption gets its
    # own pictures and three pictures of other captions, the later two only if it has an own one.
    pairing_arm(MAIN_METHOD, PRIORITY, title="MultiPair"),
    # Is the gain the renders or the pairing? Our pairing on the SD pool alone (no renders) ...
    pairing_arm("repair_no_render", NO_RENDERS, title="Multi-image pairing, original images"),
    # ... and SynC's own procedure (independent argmax, one picture per caption) on our pool: the
    # renders added to SynC. Together with the main arm and sync they make a 2 x 2.
    pairing_arm("repair_argmax", PRIORITY, ARGMAX, title="SynC + re-rendered images"),
    # Is the reuse penalty of the flows a contribution, or only "several pictures per caption"? The
    # same construction with the reuse weight fixed at 0: every flow gives each caption its best
    # allowed candidate.
    pairing_arm(
        "repair_no_reuse", PRIORITY, MULTI_IMAGE_NO_REUSE, title="MultiPair w/o reuse penalty"
    ),
    # Does it matter which captions are rendered? A seeded uniform set of the same size.
    pairing_arm(RANDOM_METHOD, RANDOM, title="Random selection"),
    # Does 40 % reach what rendering everything gives? The budget curve is 0 % (repair_no_render),
    # 40 % and 100 % (every caption rendered).
    pairing_arm("repair_all", PRIORITY_ALL, title="All captions re-rendered"),
    # Is it the stronger generator, or any second drawing of the caption? The main arm's 40 % set
    # drawn again by SD1.4 under the ``[sd_pool]`` recipe instead of FLUX (a bank of its own). With
    # repair_no_render and the main arm it makes the ladder no second picture / a second picture by
    # SD1.4 / a second picture by FLUX. The recipe of a released pool is not published; on COCO
    # the redraw aligns slightly less well with its caption than the pool picture, so the middle
    # step reads low for "a second drawing".
    pairing_arm("repair_sd14", PRIORITY, title="SD v1.4 instead of FLUX", renderer=SD_14),
    # Is a caption better trained with several images, or only trained more often? The method gives
    # a caption with several pairs more samples, so the two are told apart by three controls on the
    # main arm's pool, renders, first flow, weight, retention and cut. Fewer pictures of other
    # captions: the passes run in order, so these pairs are the main arm's without those of the
    # passes left out ...
    pairing_arm(
        "repair_related1", PRIORITY, title="MultiPair, one related image", other_pictures=1
    ),
    pairing_arm(
        "repair_related2", PRIORITY, title="MultiPair, two related images", other_pictures=2
    ),
    # ... and the main arm's pairs with every pair of a caption replaced by the caption's best
    # pair: the captions and how often each is sampled are the main arm's, the variety of pictures
    # of a caption is gone.
    pairing_arm("repair_one_image", PRIORITY, ONE_IMAGE, title="MultiPair, one image per caption"),
)
METHOD_NAMES = tuple(spec.name for spec in METHODS)
_METHODS = {spec.name: spec for spec in METHODS}
# The arm whose retained SynC pairs fix the step budget of every arm of a source
# (``stages.fit_inputs.fit_budget``): all arms train the same number of optimizer steps, so a
# difference between two arms is not a difference in training time.
BUDGET_REFERENCE = SYNC_METHOD


def stages_of(recipe: PairingRecipe | None) -> tuple[str, ...]:
    """The stages an arm needs, in order: the source stages, ``selection`` only for an arm that
    reads the pilot and ranking (not for ``random`` or ``none``), ``pairing`` for every arm that
    has a recipe, then the arm's training and evaluation. An arm without a recipe (the
    baselines ``pcmnet``, ``sync`` and ``flow``, made by stage 02) has neither of the two."""
    stages = list(BASE_STAGES)
    if recipe is not None:
        if recipe.selection.needs_selection:
            stages.append(STAGE_SELECTION)
        stages.append(STAGE_PAIRING)
    return (*stages, *ARM_STAGES)


def method_spec(name: str) -> MethodSpec:
    if name not in _METHODS:
        raise ValueError(f"Unknown method {name!r}; choose from {METHOD_NAMES}")
    return _METHODS[name]


def _selection_of(name: str) -> SelectionRecipe:
    """Which captions the arm renders: the recipe of its stage 04."""
    recipe = method_spec(name).pairing
    if recipe is None:
        raise ValueError(f"The arm {name!r} has no pairing recipe")
    return recipe.selection


def main_selection() -> SelectionRecipe:
    """Which captions the main arm renders: the recipe the analyses of the selection and the long
    class of the exposure refer to (the arm's id is ``MAIN_METHOD``)."""
    return _selection_of(MAIN_METHOD)


def random_selection() -> SelectionRecipe:
    """Which captions the random-selection arm renders (the arm's id is ``RANDOM_METHOD``): the
    set the selection analysis measures next to the main arm's."""
    return _selection_of(RANDOM_METHOD)


def method_title(name: str) -> str:
    """The display name of an arm in figures, tables and reports: the registered ``title``; an
    arm without one (a temporary arm of a test) and an unregistered name show the id with spaces."""
    spec = _METHODS.get(name)
    return spec.title if spec is not None and spec.title else name.replace("_", " ")
