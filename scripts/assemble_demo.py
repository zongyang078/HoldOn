"""Assemble the demo video: title cards and per-video clips of every track, in the order of configs/demo.yaml.

Each clip is rendered by ``holdon.visualization.demo.render_clip`` from the pipeline events (see
``scripts/make_demo.py``) into ``<results>/videos/demo_<video>_<start>-<end>s.mp4``; the cards and clips are
then joined into ``out`` of ``configs/demo.yaml`` (1920x1080); a clip's ``pauses`` freeze it at a moment
with a caption. With ``ffmpeg`` on the PATH every file is
re-encoded to H.264 for slides; otherwise it stays MPEG-4 Part 2 (``mp4v``), which VLC plays.

Usage:
    python3 scripts/assemble_demo.py [--config configs/demo.yaml] [--reuse]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.pipeline import Pipeline
from holdon.visualization.demo import ClipPart, Pause, concat_videos, pipeline_clip, render_clip, title_card


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--reuse", action="store_true", help="keep clip files that already exist")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--pipeline", default="configs/pipeline.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    cfg = load_config(args.config)
    pipe = Pipeline.from_files(args.paths, args.pipeline, args.kilter_config, args.eval_config)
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
            n = render_clip(pipeline_clip(pipe, c["video"], cfg["tracks"]), path, c["start"], c["end"])
            logging.info("%s: %d frames", path, n)
        pauses = tuple(Pause(float(p["at"]), p["text"], float(p.get("seconds", 2.0))) for p in c.get("pauses", []))
        parts.append(ClipPart(path, float(c["start"]), pauses))
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    n = concat_videos(parts, out, float(cfg["fps"]))
    print(f"wrote {out}: {n} frames, {n / float(cfg['fps']):.0f} s")


if __name__ == "__main__":
    main()
