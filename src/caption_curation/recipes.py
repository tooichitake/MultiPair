"""The recipe of a pairing arm: which captions get a render and which pairs are built.

An arm that renders is a recipe, not a pipeline: ``SelectionRecipe`` says which captions get a
FLUX.2-klein-4B (or SD1.4) render and how many, ``PairingRecipe`` adds the construction over the
SD pool plus those renders and the renderer. Stage 03 ranks the captions of a source once for all
arms; stage 04 renders what the arm's selection needs and builds its pairs. A recipe states only
what differs between arms; the method's hyper-parameters are ``[selection]`` of the configuration,
and the rules of the construction itself are constants of ``pairing.construction`` (the number of
pictures of other captions is the one a control arm lowers: ``PairingRecipe.other_pictures``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import FLUX_4B, RENDERERS, Config
from .pairing.construction import (
    CONSTRUCTIONS,
    FLOW_CONSTRUCTIONS,
    MULTI_IMAGE,
    NUM_OTHER_PICTURES,
    ONE_IMAGE,
    Construction,
)

# Which captions get a render: the pilot-trained ranking of stage 03 served in groups ("priority":
# the pilot, a poorly matched group of the captions the SD pool serves worst, the long captions;
# ``selection.priority``), a seeded uniform draw ("random"; needs no pilot and so no stage 03), or
# none (the SD pool alone).
SELECTORS = ("priority", "random", "none")


@dataclass(frozen=True)
class SelectionRecipe:
    """Which captions get a render, and how many.

    ``priority`` renders ``share`` of the captions in groups: the pilot of ``[selection]
    pilot_size`` uniformly drawn captions (their renders are inside the share's render count), then
    a poorly matched group of the captions the SD pool serves worst, then the long captions (the
    class is the ``share`` of the captions with the most words; ``selection.priority``,
    ``[selection] poor_match_share`` and ``poor_match_pool_share``). It reads the pilot and the
    ranking of stage 03. ``random`` renders a seeded uniform ``share`` of the captions without a
    pilot. ``none`` renders nothing, so it has neither share nor pilot. Every arm that renders
    states its ``share``, the part of the source's captions that get a render, in (0, 1]."""

    selector: str
    share: float | None = None

    def __post_init__(self) -> None:
        if self.selector not in SELECTORS:
            raise ValueError(f"Unknown render selector {self.selector!r}; choose from {SELECTORS}")
        if self.selector == "none":
            if self.share is not None:
                raise ValueError("A selection without renders (selector 'none') has no share")
            return
        if isinstance(self.share, bool) or not isinstance(self.share, (int, float)):
            raise ValueError(f"The {self.selector} selector states its share, got {self.share!r}")
        if not 0.0 < self.share <= 1.0 or not math.isfinite(self.share):
            raise ValueError(
                f"The {self.selector} selector requires renders: share must lie in (0, 1], "
                f"got {self.share}"
            )

    @property
    def renders(self) -> bool:
        """Whether the arm's pool holds renders."""
        return self.selector != "none"

    @property
    def renders_every_caption(self) -> bool:
        """Whether every caption of the source gets a render (share 1): the gain of a render over
        the pool picture is then known for all of them."""
        return self.renders and self.share == 1.0

    @property
    def needs_selection(self) -> bool:
        """Whether the arm reads stage 03 (the pilot, its labels and the ranking)."""
        return self.selector == "priority"


@dataclass(frozen=True)
class PairingRecipe:
    """How an arm's pairs are made: its render selection, the construction over the pool, the
    renderer of its renders and the number of pictures of other captions.

    ``construction`` is one of ``pairing.construction.CONSTRUCTIONS``. ``renderer`` is one of
    ``config.RENDERERS``: ``flux4b`` draws the arm's renders with FLUX.2-klein-4B into the
    source's render bank, ``sd14`` draws them again with SD1.4 under the ``[sd_pool]`` recipe into a
    bank of their own; an arm without renders has no renderer to choose. ``other_pictures`` is the
    number of pictures of other captions a kept caption gets at most, one flow each: the method's
    ``NUM_OTHER_PICTURES``, or fewer (at least one) for a control arm; a construction without a
    flow has none to count and keeps the default.
    """

    selection: SelectionRecipe
    construction: Construction = MULTI_IMAGE
    renderer: str = FLUX_4B
    other_pictures: int = NUM_OTHER_PICTURES

    def __post_init__(self) -> None:
        if self.construction not in CONSTRUCTIONS:
            raise ValueError(
                f"Unknown pair construction {self.construction!r}; choose from {CONSTRUCTIONS}"
            )
        if self.renderer not in RENDERERS:
            raise ValueError(f"Unknown renderer {self.renderer!r}; choose from {RENDERERS}")
        if self.renderer != FLUX_4B and not self.selection.renders:
            raise ValueError(f"An arm without renders has no {self.renderer} renderer")
        if type(self.other_pictures) is not int or not 1 <= self.other_pictures <= (
            NUM_OTHER_PICTURES
        ):
            raise ValueError(
                f"other_pictures must be an integer from 1 to the method's {NUM_OTHER_PICTURES}, "
                f"got {self.other_pictures!r}"
            )
        if self.construction not in FLOW_CONSTRUCTIONS and (
            self.other_pictures != NUM_OTHER_PICTURES
        ):
            raise ValueError(
                f"The construction {self.construction!r} gives no pictures of other captions: "
                f"it cannot ask for {self.other_pictures}"
            )

    @property
    def renders(self) -> bool:
        return self.selection.renders

    @property
    def repeats_pairs(self) -> bool:
        """Whether the arm's pairs repeat a (caption, picture) pair (``Pairs.validate``): only the
        construction ``one_image`` does, every pair of a caption being the caption's best pair."""
        return self.construction == ONE_IMAGE

    def bank_directory(self, config: Config) -> str | None:
        """The directory of the bank holding the arm's renders, relative to the project root
        (``[render] bank_directory`` or ``[redraw] bank_directory`` with the source filled in);
        None for an arm without renders."""
        if not self.renders:
            return None
        section = config.render if self.renderer == FLUX_4B else config.redraw
        return section.bank_directory.format(source=config.source.name)
