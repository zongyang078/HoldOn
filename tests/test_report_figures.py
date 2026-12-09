"""Tests for the report figures: Markdown table parsing and that every figure renders."""

from __future__ import annotations

from holdon.visualization.report_figures import (
    f1_triplet, find_row, plot_ablation, plot_depth_anchor, plot_min_duration_sweep, plot_pipeline, plot_track_comparison, prf,
    read_md_tables, save_figure,
)

TABLE = """# Title

| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 |
| --- | --- | --- | --- |
| A | 0.9 / 0.8 / **0.85** | 0.8 / 0.7 / **0.75** | 0.7 / 0.6 / **0.65** |

text

| Variant | Mean F1 |
| --- | --- |
| x | **0.5** |
"""


def test_read_md_tables_and_rows(tmp_path):
    path = tmp_path / "t.md"
    path.write_text(TABLE, encoding="utf-8")
    tables = read_md_tables(path)
    assert len(tables) == 2 and tables[1] == [{"Variant": "x", "Mean F1": "0.5"}]
    row = find_row(tables[0], "A")
    assert prf(row["P / R / F1 @>0"]) == (0.9, 0.8, 0.85)
    assert f1_triplet(row) == [0.85, 0.75, 0.65]


def test_figures_render(tmp_path):
    tracks = {"1": [0.8, 0.7, 0.6], "2": [0.9, 0.8, 0.7]}
    figs = [
        plot_pipeline(),
        plot_track_comparison(tracks, tracks, {"1": 10, "2": 5}),
        plot_depth_anchor([0.1, 0.2], [0.7, 0.8], wham_f1=0.2, flat_f1=0.75, chosen=0.2),
        plot_ablation(["a", "b"], {"m1": {"> 0": [-0.05, 0.01], "≥ 0.5": [-0.1, 0.0]},
                                   "m2": {"> 0": [-0.04, 0.0], "≥ 0.5": [-0.08, 0.01]}}),
        plot_min_duration_sweep({"a": [(1.0, 0.8, 0.9, 0.85), (2.0, 0.9, 0.8, 0.85)],
                                 "b": [(1.0, 0.7, 0.8, 0.75), (2.0, 0.8, 0.7, 0.75)]}),
    ]
    for i, fig in enumerate(figs):
        save_figure(fig, tmp_path / f"{i}.png")
        assert (tmp_path / f"{i}.png").stat().st_size > 0
