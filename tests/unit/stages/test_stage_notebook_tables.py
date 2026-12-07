"""Tables and records the stage 01-03 notebooks show."""

from __future__ import annotations

from types import SimpleNamespace

from caption_curation.stages import evaluation_tables, prepare_tables
from caption_curation.stages import features_assignment_tables as assignment_tables
from caption_curation.utils.io import write_json


def test_tradeoff_table_marks_the_selected_weight(tmp_path):
    points = [
        {
            "weight": w,
            "knee_score": k,
            "effective_images": y,
            "mean_loss_vs_own_best": x,
            "max_reuse": 3,
        }
        for w, k, y, x in ((0.0, 0.0, 10.0, 0.0), (0.1, 0.6, 30.0, 0.1), (1.0, 0.0, 40.0, 1.0))
    ]
    write_json(tmp_path / "tradeoff" / "selection.json", {"chosen_weight": 0.1, "points": points})
    table = assignment_tables.tradeoff_table(tmp_path)
    assert table["selected"].tolist() == [False, True, False]
    assert table["y normalized"].tolist() == [0.0, 2 / 3, 1.0]


def test_benchmark_table_lists_every_split_and_the_subsets_of_nocaps():
    benchmarks = {
        "coco": {"validation": {"image_count": 5000}, "test": {"image_count": 5000}},
        "nocaps": {"validation": {"image_count": 4500, "subset_counts": {"in": 1500}}},
    }
    table = prepare_tables.benchmark_table(benchmarks)
    assert table["split"].tolist() == ["validation", "test", "validation"]
    assert table["images"].tolist() == [5000, 5000, 4500]
    assert table.iloc[-1]["subsets"] == "in 1,500"


def evaluation_ctx(root):
    config = SimpleNamespace(evaluation=SimpleNamespace(benchmarks=("coco", "nocaps")))
    return SimpleNamespace(
        config=config,
        output=root / "06_evaluation" / "sync",
        stage_directory=lambda stage, method=None: root / "06_evaluation",
    )


def test_the_evaluation_notebook_lists_the_files_the_stage_wrote(tmp_path):
    ctx = evaluation_ctx(tmp_path)
    review = ctx.output / "review"
    assert evaluation_tables.review_files(ctx) == {
        "curves": [
            review / f"curves_{domain}.png"
            for domain in ("coco", "nocaps", "nocaps-in", "nocaps-near", "nocaps-out")
        ],
        "reuse": [review / "reuse.png", review / "reuse.csv"],
    }
