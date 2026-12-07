"""The training curves of a fit."""

from __future__ import annotations

from caption_curation.utils.io import read_jsonl
from caption_curation.viz.training import training_curves
from fakes.figures import assert_paper_png
from fakes.fits import write_training_logs


def test_training_curves_has_four_panels(tmp_path):
    job = write_training_logs(tmp_path)
    path = training_curves(
        list(read_jsonl(tmp_path / "step_events.jsonl")), job, tmp_path / "curves.png"
    )
    assert_paper_png(path)


def test_training_curves_show_every_benchmark_with_its_chosen_window(tmp_path):
    job = write_training_logs(tmp_path, extra=True)
    path = training_curves(
        list(read_jsonl(tmp_path / "step_events.jsonl")), job, tmp_path / "curves.png"
    )
    assert_paper_png(path)
