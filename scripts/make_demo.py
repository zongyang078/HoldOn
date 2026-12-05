"""Render a demo video and a timeline of one video with every track's contacts (on top of holdon.pipeline).

The events come from ``<results>/pipeline/<dataset>/track<N>_events.csv`` (``scripts/compare_tracks.py``)
when that file exists, otherwise ``holdon.pipeline`` predicts the video (``--rerun`` forces this). Either
way a The Way Up video is predicted without its participant and a Kilter clip by the model fitted on all of
The Way Up. Writes:

- ``<results>/videos/demo_<video>_<start>-<end>s.mp4``: 1920x1080, the video with labelled (orange) and
  predicted holds per track, a status table with Track 3's 3D distance per limb, and a moving timeline
  (``holdon.visualization.demo``);
- ``<results>/figures/timeline_<video>.png``: the timeline of the whole video, all tracks vs the labels.

Usage:
    python3 scripts/make_demo.py --video p3_orange --start 20 --end 45
    python3 scripts/make_demo.py --video k07_c2_r3 --tracks 1 3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.data.video import video_info
from holdon.pipeline import TRACKS, Pipeline
from holdon.visualization.demo import pipeline_clip, render_clip
from holdon.visualization.timeline import plot_tracks_timeline


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="video id, e.g. p3_orange or k07_c2_r3")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="end time in seconds (default: video end)")
    parser.add_argument("--tracks", nargs="+", type=int, default=list(TRACKS), choices=TRACKS)
    parser.add_argument("--rerun", action="store_true", help="predict with holdon.pipeline even if events exist")
    parser.add_argument("--out", help="output video path (default under <results>/videos/)")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--pipeline", default="configs/pipeline.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    pipe = Pipeline.from_files(args.paths, args.pipeline, args.kilter_config, args.eval_config)
    clip = pipeline_clip(pipe, args.video, args.tracks, args.rerun)
    results = Path(pipe.paths["results"])

    fig = plot_tracks_timeline(clip.gt, clip.preds, clip.fps, title=f"{clip.video_id}: labelled contacts and every track")
    fig_path = results / "figures" / f"timeline_{clip.video_id}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)

    end = args.end if args.end is not None else video_info(clip.video).num_frames / clip.fps
    out = Path(args.out) if args.out else results / "videos" / f"demo_{clip.video_id}_{args.start:g}-{end:.0f}s.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = render_clip(clip, out, args.start, args.end)
    print(f"wrote {out} ({n} frames) and {fig_path}")


if __name__ == "__main__":
    main()
