"""The scalar source-frequency stratum, the test oracle of ``metrics.concepts.frequency_bins``."""

from __future__ import annotations


def frequency_bin(count: int) -> str:
    """The stratum of one source frequency (the scalar form of ``frequency_bins``)."""
    if count == 1:
        return "1"
    if count <= 5:
        return "2-5"
    if count <= 20:
        return "6-20"
    if count <= 100:
        return "21-100"
    return ">100"
