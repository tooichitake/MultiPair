"""The benchmark registry: names, evaluated splits, subsets and the domain names generated from
them."""

from __future__ import annotations

import pytest

from caption_curation.benchmarks import (
    BENCHMARK_NAMES,
    BENCHMARKS,
    BenchmarkSpec,
    benchmark_spec,
    domain_title,
    parent_of,
)
from caption_curation.ingest.benchmarks import NOCAPS_DOMAINS


def test_the_registry_has_coco_flickr30k_and_nocaps_in_this_order() -> None:
    assert BENCHMARK_NAMES == ("coco", "flickr30k", "nocaps")
    assert [(spec.name, spec.split, spec.loader) for spec in BENCHMARKS] == [
        ("coco", "test", "karpathy"),
        ("flickr30k", "test", "karpathy"),
        ("nocaps", "validation", "nocaps"),  # NoCaps publishes no test annotations
    ]


def test_an_unknown_benchmark_is_an_error_naming_the_choices() -> None:
    assert benchmark_spec("flickr30k").title == "Flickr30k"
    with pytest.raises(ValueError, match=r"Unknown benchmark 'cifar'.*coco"):
        benchmark_spec("cifar")


def test_the_domains_of_a_benchmark_are_itself_then_its_subsets() -> None:
    assert benchmark_spec("coco").domains() == ("coco",)
    assert benchmark_spec("nocaps").domains() == (
        "nocaps",
        "nocaps-in",
        "nocaps-near",
        "nocaps-out",
    )


def test_the_subsets_are_the_ones_the_nocaps_loader_writes() -> None:
    assert benchmark_spec("nocaps").subsets == tuple(NOCAPS_DOMAINS.values())


def test_a_domain_is_found_through_the_specs_not_by_splitting_its_name() -> None:
    nocaps = benchmark_spec("nocaps")
    assert parent_of("nocaps") == (nocaps, None)
    assert parent_of("nocaps-near") == (nocaps, "near")
    assert parent_of("coco") == (benchmark_spec("coco"), None)
    for name in ("coco-in", "nocaps-", "nocaps-in-domain", "NoCaps"):
        with pytest.raises(ValueError, match="Unknown domain"):
            parent_of(name)


def test_every_domain_of_every_benchmark_has_a_distinct_title() -> None:
    titles = {domain: domain_title(domain) for spec in BENCHMARKS for domain in spec.domains()}
    assert titles["coco"] == "COCO" and titles["nocaps"] == "NoCaps"
    assert titles["nocaps-in"] == "NoCaps in-domain"
    assert titles["nocaps-out"] == "NoCaps out-of-domain"
    assert len(set(titles.values())) == len(titles)


def test_every_subset_needs_a_title() -> None:
    with pytest.raises(ValueError, match="every subset needs a title"):
        BenchmarkSpec("x", "X", "test", "karpathy", subsets=("a", "b"), subset_titles=("A",))
