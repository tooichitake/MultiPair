"""A synthetic run tree in the layout the report reads, written by stage (``source``, ``pairing``,
``fits``, ``audit``) and composed by ``writer.TreeWriter``."""

from fakes.report_records import CAPTIONS, SourceSpec, level

from .audit import audit_mean
from .writer import TreeWriter, paper_spec

__all__ = ["CAPTIONS", "SourceSpec", "TreeWriter", "audit_mean", "level", "paper_spec"]
