"""What a captioner gives the stages: the one-time preparation and the kit of an arm's fits.

A captioner is one module ``stages/captioner_<name>.py`` that ends with ``STAGE = <Name>Stage()``,
one entry of ``registry.CAPTIONERS`` and one recipe section of the configuration
(``Config.<name>``).
``registry.captioner_stage(config)`` is the only place that chooses a captioner by its name; stage
05 (``stages.training``) and its concurrent child (``stages.training_fits``) call the methods below
and know no captioner. Stage 06 decodes nothing and loads no model: it reads what the fits stored.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    from ..context import RunContext
    from ..training.kit import FitKit


class Prepared(Protocol):
    """What ``CaptionerStage.prepare`` made or found: the kit is built from it and the stage
    summary records it."""

    def record(self) -> dict:
        """The preparation as the stage summary records it (empty when nothing was prepared)."""


class NothingPrepared:
    """The preparation of a captioner that has none."""

    def record(self) -> dict:
        return {}


PreparedT = TypeVar("PreparedT", bound=Prepared)


class CaptionerStage(ABC, Generic[PreparedT]):
    """A captioner's stage object; ``PreparedT`` is the type of its preparation, which
    ``prepare`` returns and ``fit_kit`` takes back."""

    name: ClassVar[str]  # the registry name and the configuration section
    dictionary: ClassVar[dict]  # the data dictionary of this captioner's stage-05 outputs
    # How many fits of one arm may train side by side on the GPU of this host at most (the
    # machine setting ``[training] concurrent_fits`` is cut to it): None leaves it to the machine.
    max_concurrent_fits: ClassVar[int | None] = None

    @abstractmethod
    def prepare(self, ctx: RunContext) -> PreparedT:
        """What is made or read once per process before the fits start (arrays, banks; a
        ``NothingPrepared`` for a captioner that has none). The stage and every concurrent child
        call it once and build the kit from it."""

    @abstractmethod
    def fit_kit(self, ctx: RunContext, method: str, prepared: PreparedT) -> FitKit:
        """The kit of the fits of arm ``method``, from the preparation of this process."""
