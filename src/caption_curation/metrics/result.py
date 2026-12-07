"""The result of one metric family: per-image arrays and corpus summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class MetricResult:
    """Per-image arrays (aligned with the inputs) and corpus summaries of one metric family.

    ``per_image`` values are float arrays (NaN where the metric is undefined for an image) or
    boolean arrays; ``lists`` holds per-image variable-length values such as object lists.
    """

    per_image: dict[str, np.ndarray]
    summary: dict[str, Any]
    lists: dict[str, list] = field(default_factory=dict)
