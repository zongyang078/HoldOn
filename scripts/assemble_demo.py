"""Assemble the demo video from the parts listed in configs/demo.yaml, in order.

Part kinds:

- ``raw``: the input video alone with a caption (``holdon.visualization.focus_demo.raw_segment``);
- ``terminal``: a terminal card that types a command and prints its output (``terminal_segment``);
- ``focus``: one point per clip, zoomed on the climber, with each limb's hold per track and the focus limb's
  timeline; optional slow motion and captioned freezes (``focus_segment``);
- ``card`` and ``clip``: the older full-frame title card and overview clip (``holdon.visualization.demo``).

Every track's events come from ``holdon.pipeline`` with the pipeline config named in demo.yaml (cached in
``<results>/<out_dir>/<dataset>/track<N>_events.csv`` by ``scripts/compare_tracks.py``, else predicted): a
The Way Up video by the model fitted without its participant, a Kilter clip by the one fitted on all of
The Way Up. The result is re-encoded to H.264 when ``ffmpeg`` is on the PATH.

Usage:
    python3 scripts/assemble_demo.py [--config configs/demo.yaml]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from holdon.config import load_config
from holdon.pipeline import Pipeline
from holdon.visualization.demo import ClipPart, Pause, concat_videos, pipeline_clip, render_clip, title_card
from holdon.visualization.focus_demo import (
    DemoStyle, Freeze, Slow, focus_segment, raw_segment, terminal_segment, write_frames,
)


def still(image: np.ndarray, seconds: float, fps: float):
    """``image`` repeated for ``seconds``."""
    for _ in range(int(round(seconds * fps))):
        yield image


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--reuse", action="store_true", help="old-style clips: keep files that already exist")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    cfg = load_config(args.config)
    fps = float(cfg["fps"])
    pipe = Pipeline.from_files(args.paths, cfg.get("pipeline", "configs/pipeline.yaml"), args.kilter_config,
                               args.eval_config)
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)

    kinds = {k for part in cfg["parts"] for k in part}
    if kinds <= {"card", "clip", "seconds"}:  # the older layout: full-frame cards and overview clips
        videos = Path(pipe.paths["results"]) / "videos"
        videos.mkdir(parents=True, exist_ok=True)
        parts = []
        for part in cfg["parts"]:
            if "card" in part:
                parts.append((title_card(part["card"]), float(part.get("seconds", cfg["card_seconds"]))))
                continue
            c = part["clip"]
            path = videos / f"demo_{c['video']}_{c['start']:g}-{c['end']:g}s.mp4"
            if not (args.reuse and path.exists()):
                render_clip(pipeline_clip(pipe, c["video"], cfg["tracks"]), path, c["start"], c["end"])
            pauses = tuple(Pause(float(p["at"]), p["text"], float(p.get("seconds", 2.0)))
                           for p in c.get("pauses", []))
            parts.append(ClipPart(path, float(c["start"]), pauses))
        n = concat_videos(parts, out, fps)
        print(f"wrote {out}: {n} frames, {n / fps:.0f} s")
        return

    style = DemoStyle(**cfg["fonts"])
    clips = {}

    def clip(video: str):
        if video not in clips:
            clips[video] = pipeline_clip(pipe, video, cfg["tracks"])
        return clips[video]

    segments = []
    for part in cfg["parts"]:
        if "raw" in part:
            p = part["raw"]
            segments.append(raw_segment(clip(p["video"]), p["start"], p["end"], style, p["text"],
                                        float(p.get("crop_height", 1.0))))
        elif "terminal" in part:
            p = part["terminal"]
            segments.append(terminal_segment(p["lines"], style, fps, hold_s=float(p.get("hold", 3.0)),
                                             title=p.get("title", "")))
        elif "focus" in part:
            p = part["focus"]
            segments.append(focus_segment(
                clip(p["video"]), p["start"], p["end"], style, p["title"], p.get("subtitle", ""),
                focus=p.get("limb"), crop_height=float(p.get("crop_height", 0.5)), hint=p.get("hint", ""),
                slow=[Slow(float(s["from"]), float(s["to"]), float(s.get("factor", 0.5))) for s in p.get("slow", [])],
                freezes=[Freeze(float(f["at"]), f["text"], float(f.get("seconds", 3.5)))
                         for f in p.get("freezes", [])]))
        elif "card" in part:
            segments.append(still(title_card(part["card"]), float(part.get("seconds", cfg["card_seconds"])), fps))
        else:
            raise ValueError(f"unknown demo part: {sorted(part)}")
    n = write_frames(segments, out, fps)
    print(f"wrote {out}: {n} frames, {n / fps:.0f} s")


if __name__ == "__main__":
    main()
