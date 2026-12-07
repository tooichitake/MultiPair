"""The benchmarks a study evaluates: COCO and Flickr30k (Karpathy test splits) and NoCaps (its
official validation split, with the in-domain, near-domain and out-of-domain images as subsets).

A benchmark is a registry entry (``BenchmarkSpec``) and is chosen by name in ``[evaluation]
benchmarks`` (the first is the source's own). Every benchmark is a population of its own: its
evaluated split is complete, every fit decodes it in every window, and nothing about it is hidden
from a stage. The names of the domains of a benchmark (``nocaps``, ``nocaps-in``, ...) are
generated from its spec and found again through ``parent_of``, never by splitting a string.

This module imports nothing of the configuration, so the config validation and the ingest code
read it without the arm registry.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_SEPARATOR = "-"  # "nocaps-out": the out-of-domain images of NoCaps


@dataclass(frozen=True)
class BenchmarkSpec:
    """One benchmark.

    ``name`` is the key of its records and of ``[evaluation.<name>]`` in the dataset catalog;
    ``split`` is the evaluated split ("test" of a Karpathy release, "validation" for NoCaps, which
    publishes no test annotations); ``loader`` names how stage 01 reads it (``karpathy`` or
    ``nocaps``); ``subsets`` are the parts scored as separate corpora of their own images
    (NoCaps: in, near, out) with their display names in ``subset_titles``.
    """

    name: str
    title: str
    split: str
    loader: str
    subsets: tuple[str, ...] = ()
    subset_titles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.subsets) != len(self.subset_titles):
            raise ValueError(f"{self.name}: every subset needs a title")

    def subset_domain(self, subset: str) -> str:
        """The domain name of one of the benchmark's subsets ("nocaps" and "in": "nocaps-in")."""
        return f"{self.name}{_SEPARATOR}{subset}"

    def domains(self) -> tuple[str, ...]:
        """The benchmark as scored: itself, then each of its subsets."""
        return (self.name, *(self.subset_domain(subset) for subset in self.subsets))


BENCHMARKS = (
    BenchmarkSpec("coco", "COCO", "test", "karpathy"),
    BenchmarkSpec("flickr30k", "Flickr30k", "test", "karpathy"),
    BenchmarkSpec(
        "nocaps",
        "NoCaps",
        "validation",
        "nocaps",
        subsets=("in", "near", "out"),
        subset_titles=("In-domain", "Near-domain", "Out-of-domain"),
    ),
)
BENCHMARK_NAMES = tuple(spec.name for spec in BENCHMARKS)
_BENCHMARKS = {spec.name: spec for spec in BENCHMARKS}
# domain name -> (benchmark, subset or None), built from the specs
_DOMAINS = {
    domain: (spec, subset)
    for spec in BENCHMARKS
    for domain, subset in zip(spec.domains(), (None, *spec.subsets), strict=True)
}


def benchmark_spec(name: str) -> BenchmarkSpec:
    if name not in _BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {BENCHMARK_NAMES}")
    return _BENCHMARKS[name]


def parent_of(domain: str) -> tuple[BenchmarkSpec, str | None]:
    """The benchmark of a domain name and its subset (None for the benchmark itself):
    ``nocaps-out`` -> (the NoCaps spec, ``out``)."""
    if domain not in _DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; choose from {tuple(_DOMAINS)}")
    return _DOMAINS[domain]


def domains_of(names: Iterable[str]) -> list[str]:
    """The domains of the benchmarks ``names``, each benchmark followed by its subsets."""
    return [domain for name in names for domain in benchmark_spec(name).domains()]


def domain_title(domain: str) -> str:
    """The display name of a domain: "COCO", "NoCaps", "NoCaps in-domain"."""
    spec, subset = parent_of(domain)
    if subset is None:
        return spec.title
    return f"{spec.title} {spec.subset_titles[spec.subsets.index(subset)].lower()}"


def subset_images(
    image_ids: Sequence[str], assignment: Mapping[str, str], subset: str
) -> list[str]:
    """The images of ``subset`` in the split's order. ``assignment`` is the ``subsets.json`` of
    stage 01 (the subset of every image of the benchmark). The window scorer and stage 06 read a
    subset through this function, as a corpus of these images alone."""
    return [image for image in image_ids if assignment[image] == subset]
