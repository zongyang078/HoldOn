"""Detect hold contacts in one video with any of the three tracks (system entry point).

Given a video id of The Way Up (``p3_orange``) or a labelled Kilter climb (``k07_c2_r3``), each track is
fitted on The Way Up (without the video's participant for a The Way Up video, on all 22 videos for Kilter;
``holdon.pipeline``) and predicts the video's contact events. Inputs are the installed dataset and the
official pose / distance versions of ``configs/paths.yaml``. Writes ``<results>/pipeline/<video_id>/``:

- ``track<N>_events.csv``: contact events (docs/interfaces.md §4),
- ``summary.md``: per track the fitted values, the number of events and, if the video is labelled, P / R / F1.

Usage:
    python3 scripts/detect_contacts.py --video p3_orange
    python3 scripts/detect_contacts.py --video k07_c2_r3 --tracks 1 3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.evaluation.metrics import evaluate
from holdon.evaluation.report import metrics_table
from holdon.events import write_events
from holdon.pipeline import TRACKS, Pipeline


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="video id, e.g. p3_orange or k07_c2_r3")
    parser.add_argument("--tracks", nargs="+", type=int, default=list(TRACKS), choices=TRACKS)
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--pipeline", default="configs/pipeline.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    pipe = Pipeline.from_files(args.paths, args.pipeline, args.kilter_config, args.eval_config)
    source = pipe.find(args.video)
    out_dir = Path(pipe.paths["results"]) / pipe.cfg["out_dir"] / source.video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    fitted_on = ("The Way Up without participant " f"{source.participant}" if source.participant is not None
                 else "all 22 The Way Up videos")
    lines = [f"# Contacts in {source.video_id} ({source.dataset})", "",
             f"Every track fitted on {fitted_on} (`holdon.pipeline`).", ""]
    rows = []
    for track in args.tracks:
        events = pipe.detect(track, source)
        write_events(events, out_dir / f"track{track}_events.csv")
        model = pipe.model_for(track, source)
        name = pipe.cfg["tracks"][track]["name"]
        lines.append(f"- **{name}**: {len(events)} events; fitted values: "
                     + ", ".join(f"`{k}` = {v}" for k, v in model.chosen.items()))
        labeled = pipe.labeled([source])
        if labeled[source.video_id]:
            rows.append((name, evaluate({source.video_id: events}, labeled, pipe.thresholds)))
    if rows:
        n_gt = len(pipe.labeled([source])[source.video_id])
        lines += ["", f"Against the {n_gt} labelled contacts (wall pushes `w` count as FN):", ""]
        lines += metrics_table(rows, pipe.thresholds, "Track")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
