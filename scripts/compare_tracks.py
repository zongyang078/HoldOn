"""Three-track comparison on The Way Up (LOPO) and Kilter (cross-dataset), all through one interface.

Runs every track on every video of both datasets with ``holdon.pipeline`` (a The Way Up video is predicted
by the model fitted without its participant, a Kilter clip by the model fitted on all 22 The Way Up
videos) and scores the events with the shared evaluation (docs/interfaces.md §5). Writes:

- ``<results>/pipeline/<dataset>/track<N>_events.csv``: the events of every video,
- ``results/tables/track_comparison.md`` (``--out``): P / R / F1 per track and dataset, hands / feet,
  false hand contacts, occluded hand frame recall.

The The Way Up numbers equal those of each track's own script (``tune_track1.py``, ``run_track2.py``,
``run_track3.py``), which this script re-derives from one place.

Usage:
    python3 scripts/compare_tracks.py [--tracks 1 2 3] [--datasets wayup kilter]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.evaluation.grouped import by_limb_type, occlusion_frame_recall
from holdon.evaluation.metrics import FEET, HANDS, video_counts
from holdon.evaluation.report import metrics_table, threshold_label
from holdon.events import write_events
from holdon.pipeline import DATASETS, TRACKS, Pipeline

TITLES = {"wayup": "The Way Up — 22 videos, leave-one-participant-out",
          "kilter": "Kilter — 14 climbs, fitted on all of The Way Up, nothing retuned"}


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tracks", nargs="+", type=int, default=list(TRACKS), choices=TRACKS)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--pipeline", default="configs/pipeline.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--out", default="results/tables/track_comparison.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    pipe = Pipeline.from_files(args.paths, args.pipeline, args.kilter_config, args.eval_config)
    th = pipe.thresholds
    versions = pipe.paths["versions"]
    lines = ["# Three-track comparison", "",
             "Made by `scripts/compare_tracks.py` (`holdon.pipeline`). Macro average over the videos; matching "
             "and metrics as in docs/interfaces.md §5 (wall pushes `w` are never predicted and count as FN). "
             "Configs: `configs/pipeline.yaml`.", "",
             "Recall ceilings: the 2 s minimum duration of Tracks 1 and 3 leaves out 137 of the 939 The Way Up contacts (34 of 222 on Kilter); Track 2's 1 s leaves out 40 of 939 (15 of 222); wall pushes are never predicted (docs/final_report.md §3)."]
    for dataset in args.datasets:
        sources = pipe.sources(dataset)
        labeled = pipe.labeled(sources)
        ds = pipe.cfg["datasets"][dataset]
        lines += ["", f"## {TITLES[dataset]}", "",
                  f"Inputs: pose `{versions[ds['pose2d']]}` (Tracks 1, 2), distances `{versions[ds['distance3d']]}` "
                  f"(Track 3); {sum(map(len, labeled.values()))} labelled contacts.", ""]
        rows, extra = [], []
        for track in args.tracks:
            preds = pipe.detect_all(track, sources)
            out = Path(pipe.paths["results"]) / pipe.cfg["out_dir"] / dataset / f"track{track}_events.csv"
            write_events([e for s in sources for e in preds[s.video_id]], out)
            name = pipe.cfg["tracks"][track]["name"]
            limbs = by_limb_type(preds, labeled, th)
            rows += [(name if part == "all" else f"{name}, {part}", limbs[part]) for part in ("all", "hands", "feet")]
            hand = [video_counts(preds[v], [le.event for le in labeled[v]], th, HANDS)[th[0]] for v in labeled]
            occ = occlusion_frame_recall(preds, labeled, HANDS)
            foot_occ = occlusion_frame_recall(preds, labeled, FEET)
            extra.append(f"| {name} | {sum(c.fp for c in hand)} | {sum(c.tp for c in hand)} of "
                         f"{sum(c.tp + c.fn for c in hand)} | {occ['occluded'].recall:.3f} | "
                         f"{occ['visible'].recall:.3f} | {foot_occ['occluded'].recall:.3f} |")
        lines += metrics_table(rows, th, "Track")
        lines += ["", f"Hand contacts at tIoU {threshold_label(th[0])} (pooled over videos) and occluded / visible "
                  "contact frame recall:", "",
                  "| Track | false hand contacts | correct hand contacts | occluded hand frames | "
                  "visible hand frames | occluded foot frames |",
                  "| --- | --- | --- | --- | --- | --- |", *extra]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
