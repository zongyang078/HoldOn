"""Make the summary figures of the final report from the tables in ``results/tables/``.

Writes to ``<results>/figures/``:

- ``report_pipeline.png``: block diagram of the system;
- ``report_track_comparison.png``: F1 of every track at three tIoU thresholds on both datasets, and false
  hand contacts on The Way Up;
- ``report_depth_anchor.png``: Track 3 frame-level F1 against the assumed pelvis offset;
- ``report_ablation.png``: Track 2 ablation, change in F1 per removed feature group;
- ``min_duration_sweep.png``: precision / recall / F1 against the minimum contact duration (the same figure
  ``scripts/min_duration_study.py`` writes, redrawn from its table).

Run after the tables exist (``scripts/compare_tracks.py``, ``scripts/run_ablation.py``,
``scripts/check_depth_anchor.py``, ``scripts/min_duration_study.py``):

    python3 scripts/make_report_figures.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.visualization.report_figures import (
    f1_triplet, find_row, plot_ablation, plot_depth_anchor, plot_min_duration_sweep, plot_pipeline,
    plot_track_comparison, prf, read_md_tables, save_figure,
)

log = logging.getLogger(__name__)

TRACKS = {  # figure label -> row label in track_comparison.md
    "1 — 2D rule": "Track 1 - 2D rule",
    "2 v1 — SVM, 2D cues": "Track 2 - SVM on 2D cues",
    "2 v3 — trees, 2D + 3D cues": None,  # from the Track 2 v3 tables
    "3 — 3D rule": "Track 3 - 3D distance rule",
}
ABLATION = {  # figure label -> row label in the ablation tables
    "without 2D overlap": "without 2D overlap",
    "without stillness": "without stillness",
    "without temporal context": "without temporal context",
    "without 3D distance": "without 3D distance",
    "3D distance only": "3D distance only (+ context)",
}
OFFSETS = (0.10, 0.15, 0.20, 0.25, 0.30)


def main() -> None:
    """Read the tables, draw the four figures and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--comparison", default="track_comparison.md")
    parser.add_argument("--v3", default="track2_rtmw-x-384_2026-11-18_v3.md")
    parser.add_argument("--v3-kilter", default="track2_kilter.md")
    parser.add_argument("--ablation-svm", default="track2_ablation.md", help="v2: SVM on 2D + 3D cues")
    parser.add_argument("--ablation-trees", default="track2_v3_ablation.md")
    parser.add_argument("--depth", default="track3_depth_anchor.md")
    parser.add_argument("--min-duration", default="min_duration_study.md")
    parser.add_argument("--sweep-tracks", nargs=2, default=["Track 1 (fingertip / toe)", "Track 3"],
                        help="panel names of the two fixed-duration tables, in file order")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = Path(load_config(args.paths)["results"])
    tables, figures = results / "tables", results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    comp = [t for t in read_md_tables(tables / args.comparison) if t and "P / R / F1 @>0" in t[0]]
    hands = [t for t in read_md_tables(tables / args.comparison) if t and "false hand contacts" in t[0]]
    v3_wayup = find_row(read_md_tables(tables / args.v3)[0], "all")
    v3_kilter = find_row([r for t in read_md_tables(tables / args.v3_kilter) for r in t],
                         "Track 2 v3 - boosted trees on 2D + 3D cues")
    svm = read_md_tables(tables / args.ablation_svm)[0]
    trees = read_md_tables(tables / args.ablation_trees)[0]

    wayup, kilter, false_hands = {}, {}, {}
    for name, row in TRACKS.items():
        if row is None:
            wayup[name], kilter[name] = f1_triplet(v3_wayup), f1_triplet(v3_kilter)
            false_hands[name] = int(find_row(trees, "all cues")["false hand contacts"])
        else:
            wayup[name], kilter[name] = f1_triplet(find_row(comp[0], row)), f1_triplet(find_row(comp[1], row))
            false_hands[name] = int(find_row(hands[0], row)["false hand contacts"])

    deltas = {}
    for model, table in (("SVM (v2)", svm), ("boosted trees (v3)", trees)):
        full = find_row(table, "all cues")
        deltas[model] = {  # the table's own delta at tIoU > 0 (from unrounded scores), else from the columns
            "> 0": [float(find_row(table, r)["Δ F1 @>0"]) for r in ABLATION.values()],
            "≥ 0.5": [float(find_row(table, r)["F1 @≥0.5"]) - float(full["F1 @≥0.5"]) for r in ABLATION.values()],
        }

    depth = read_md_tables(tables / args.depth)[0]
    mean_f1 = {next(iter(r.values())): float(r["Mean F1"]) for r in depth if r["Mean F1"]}

    # The first two tables keyed by "min duration" with P / R / F1 columns: Track 1, then Track 3.
    sweeps = [t for t in read_md_tables(tables / args.min_duration)
              if t and "min duration" in t[0] and "P / R / F1 @>0" in t[0]][:2]
    curves = {f"({chr(97 + i)}) {name}": [(float(r["min duration"].removesuffix(" s")), *prf(r["P / R / F1 @>0"]))
                                          for r in rows]
              for i, (name, rows) in enumerate(zip(args.sweep_tracks, sweeps))}

    outputs = {
        "report_pipeline.png": plot_pipeline(),
        "report_track_comparison.png": plot_track_comparison(wayup, kilter, false_hands),
        "report_depth_anchor.png": plot_depth_anchor(
            OFFSETS, [mean_f1[f"torso {o:.2f} m"] for o in OFFSETS], mean_f1["WHAM depth (no anchoring)"],
            mean_f1["2.5D fallback (in-plane)"], chosen=0.20),
        "report_ablation.png": plot_ablation(list(ABLATION), deltas),
        "min_duration_sweep.png": plot_min_duration_sweep(curves),
    }
    for name, fig in outputs.items():
        save_figure(fig, figures / name)
        log.info("wrote %s", figures / name)


if __name__ == "__main__":
    main()
