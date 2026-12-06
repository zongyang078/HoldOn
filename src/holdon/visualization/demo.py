"""Demo video frames: the climbing video with every track's contacts, a status table and a moving timeline.

Layout (``FRAME_SIZE``, landscape 1920x1080 for slides): the portrait video on the left, scaled to the full
height, with all hold boxes (thin), the labelled contact holds (orange) and each track's contact holds in
its colour (``holdon.visualization.timeline.TRACK_COLORS``); top right, ``status_panel`` with the hold of
each limb per track; bottom right, ``plot_tracks_timeline`` of the clip with a cursor at the current frame.
``pipeline_clip`` gathers a video's inputs and every track's events through ``holdon.pipeline``.
Called by ``scripts/make_demo.py`` and ``scripts/assemble_demo.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from holdon.data.external import Distance3D, Pose2D
from holdon.data.video import iter_frames
from holdon.data.wayup import Hold
from holdon.events import LIMBS, ContactEvent, read_events
from holdon.models.rules import LIMB_KEYPOINTS
from holdon.pipeline import Pipeline
from holdon.visualization.overlay import (
    GT_COLOR, KEYPOINT_COLOR, draw_holds, draw_keypoints, hex_to_bgr, highlight_holds, open_video_writer,
    status_panel, to_h264,
)
from holdon.visualization.timeline import track_color, plot_tracks_timeline, render_timeline

FRAME_SIZE: tuple[int, int] = (1920, 1080)  # width, height of every demo frame
PANEL_HEIGHT = 500                           # status table; the timeline takes the rest of the right column
HOLD_COLOR: tuple[int, int, int] = (200, 200, 200)  # every hold box, thin light grey
LEGEND = ("Boxes: orange = labelled contact, then one coloured box per track (T1 magenta, T2 blue, T3 green).",
          "Timeline: a red outline marks a predicted contact with no labelled contact on that hold.")


@dataclass
class DemoClip:
    """Everything drawn for one video."""

    video_id: str
    video: Path
    fps: float
    holds: list[Hold]
    gt: list[ContactEvent]
    preds: dict[str, list[ContactEvent]]  # track name -> events
    pose: Pose2D | None = None             # keypoints to draw (fingertips / toes)
    dist: Distance3D | None = None         # Track 3 distances, shown under each limb
    caption: str = ""                      # second header line, e.g. how the tracks were fitted


def pipeline_clip(pipe: Pipeline, video_id: str, tracks: Sequence[int], rerun: bool = False) -> DemoClip:
    """A video's demo inputs with the events of ``tracks``.

    Events are read from ``<results>/pipeline/<dataset>/track<N>_events.csv`` (``scripts/compare_tracks.py``)
    when present, else predicted by ``pipe`` (``rerun`` forces this); either way a The Way Up video comes
    from the model fitted without its participant and a Kilter clip from the one fitted on all of The Way Up.
    """
    source = pipe.find(video_id)
    preds = {}
    for track in tracks:
        name = pipe.cfg["tracks"][track]["name"]
        cached = Path(pipe.paths["results"]) / pipe.cfg["out_dir"] / source.dataset / f"track{track}_events.csv"
        if cached.exists() and not rerun:
            preds[name] = [e for e in read_events(cached) if e.video_id == video_id]
        else:
            preds[name] = pipe.detect(track, source)
    pose = pipe.load(source, 1).pose if {1, 2} & set(tracks) else None
    dist = pipe.load(source, 3).dist if 3 in tracks else None
    info = pipe.load(source, tracks[0])
    caption = (f"The Way Up, fitted without participant {source.participant}" if source.participant is not None
               else "Kilter, fitted on all 22 The Way Up videos")
    return DemoClip(video_id, source.video, info.fps, info.holds, info.gt, preds, pose, dist, caption)


def active_holds(events: Iterable[ContactEvent], t: int) -> dict[str, str | None]:
    """Limb -> hold id of the event covering frame ``t`` (None if none)."""
    out: dict[str, str | None] = {limb: None for limb in LIMBS}
    for e in events:
        if e.start_frame <= t <= e.end_frame:
            out[e.limb] = e.hold_id
    return out


def nearest_3d(dist: Distance3D, t: int) -> dict[str, str]:
    """Limb -> ``3D: 4 cm to hold 12`` at frame ``t`` (closest hold by Track 3's distance)."""
    out = {}
    for limb in LIMBS:
        row = dist.limb(limb)[t]
        if np.isfinite(row).any():
            i = int(np.nanargmin(row))
            out[limb] = f"3D: {row[i] * 100:.0f} cm to hold {dist.hold_ids[i]}"
    return out


def _scaled(holds: Sequence[Hold], s: float, dx: int) -> list[Hold]:
    return [replace(h, x1=int(h.x1 * s) + dx, y1=int(h.y1 * s), x2=int(h.x2 * s) + dx, y2=int(h.y2 * s))
            for h in holds]


def render_clip(clip: DemoClip, out_path: str | Path, start_s: float = 0.0, end_s: float | None = None,
                keypoints: str = "fingertip_toe") -> int:
    """Write the demo video of ``[start_s, end_s]`` of ``clip``; returns the number of frames."""
    width, height = FRAME_SIZE
    cap = cv2.VideoCapture(str(clip.video))
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    s = height / vh
    left = int(round(vw * s))
    right = width - left
    first = int(round(start_s * clip.fps))
    last = n - 1 if end_s is None else min(n - 1, int(round(end_s * clip.fps)) - 1)

    fig = plot_tracks_timeline(clip.gt, clip.preds, clip.fps, window_s=(first / clip.fps, (last + 1) / clip.fps),
                               figsize=(12, 12 * (height - PANEL_HEIGHT) / right), legend=False)
    timeline = render_timeline(fig, right)
    timeline_img = cv2.resize(timeline.image, (right, height - PANEL_HEIGHT), interpolation=cv2.INTER_AREA)
    sy = timeline_img.shape[0] / timeline.image.shape[0]

    holds = _scaled(clip.holds, s, 0)
    colors = {name: hex_to_bgr(track_color(name)) for name in clip.preds}
    tips = ({limb: [clip.pose.track(k)[0] for k in names] for limb, names in LIMB_KEYPOINTS[keypoints].items()}
            if clip.pose is not None else {})
    writer = open_video_writer(out_path, clip.fps, FRAME_SIZE)
    written = 0
    for t, frame in iter_frames(clip.video):
        if t < first:
            continue
        if t > last:
            break
        img = cv2.resize(frame, (left, height), interpolation=cv2.INTER_AREA)
        g = active_holds(clip.gt, t)
        p = {name: active_holds(ev, t) for name, ev in clip.preds.items()}
        img = draw_holds(img, holds, label=True, color=HOLD_COLOR, thickness=1)
        img = highlight_holds(img, holds, [h for h in g.values() if h], GT_COLOR, 3, pad=3)
        for i, name in enumerate(clip.preds):
            img = highlight_holds(img, holds, [h for h in p[name].values() if h], colors[name], 2, pad=7 + 4 * i)
        img = draw_keypoints(img, [(x * s, y * s) for trs in tips.values() for tr in trs for x, y in [tr[t]]],
                             KEYPOINT_COLOR, radius=3)

        header = [f"{clip.video_id}   t = {t / clip.fps:5.1f} s", clip.caption] if clip.caption else \
            [f"{clip.video_id}   t = {t / clip.fps:5.1f} s"]
        notes = nearest_3d(clip.dist, t) if clip.dist is not None and t < clip.dist.num_frames else None
        panel = status_panel((right, PANEL_HEIGHT), g, p, colors, header, notes, legend=LEGEND)

        strip = timeline_img.copy()
        x = int(round(timeline.column((t + 0.5) / clip.fps) * right / timeline.image.shape[1]))
        cv2.line(strip, (x, int(timeline.y_top * sy)), (x, int(timeline.y_bottom * sy)), (0, 0, 0), 2)

        canvas = np.full((height, width, 3), 255, np.uint8)
        canvas[:, :left] = img
        canvas[:PANEL_HEIGHT, left:] = panel
        canvas[PANEL_HEIGHT:, left:] = strip
        writer.write(canvas)
        written += 1
    writer.release()
    if not written:
        raise ValueError(f"no frames in [{start_s}, {end_s}] s of {clip.video}")
    to_h264(out_path)
    return written


def title_card(lines: Sequence[str | Sequence[str]], size: tuple[int, int] = FRAME_SIZE) -> np.ndarray:
    """White frame with centred text: the first line large, the rest smaller.

    A line given as a list is a table row: its first cell left-aligned, the others in fixed columns.
    """
    width, height = size
    card = np.full((height, width, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [(1.6, 3)] + [(0.95, 2)] * (len(lines) - 1)
    total = sum(int(60 * sc) + 10 for sc, _ in sizes)
    y = (height - total) // 2 + 50
    for line, (sc, th) in zip(lines, sizes):
        if isinstance(line, str):
            (w, _), _ = cv2.getTextSize(line, font, sc, th)
            cv2.putText(card, line, ((width - w) // 2, y), font, sc, (30, 30, 30), th, cv2.LINE_AA)
        else:
            cells = list(line)
            xs = [160] + [1080 + 230 * i for i in range(len(cells) - 1)]
            for x, cell in zip(xs, cells):
                cv2.putText(card, str(cell), (x, y), font, sc, (30, 30, 30), th, cv2.LINE_AA)
        y += int(60 * sc) + 10
    return card


@dataclass(frozen=True)
class Pause:
    """Freeze a clip at ``at_s`` (time in the source video) for ``seconds``, with ``text`` in a caption band."""

    at_s: float
    text: str
    seconds: float = 2.0


@dataclass(frozen=True)
class ClipPart:
    """A rendered clip file that starts at ``start_s`` of its source video, with optional pauses."""

    path: Path
    start_s: float = 0.0
    pauses: tuple[Pause, ...] = ()


CAPTION_HEIGHT = 90


def caption_band(frame: np.ndarray, text: str) -> np.ndarray:
    """``frame`` with ``text`` in white on a dark band across the bottom (ASCII; OpenCV Hershey font)."""
    out = frame.copy()
    h, w = out.shape[:2]
    band = out[h - CAPTION_HEIGHT:]
    band[:] = (band * 0.15 + 20).astype(np.uint8)
    font, sc, th = cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2
    (tw, _), _ = cv2.getTextSize(text, font, sc, th)
    if tw > w - 40:
        sc *= (w - 40) / tw
        (tw, _), _ = cv2.getTextSize(text, font, sc, th)
    cv2.putText(out, text, ((w - tw) // 2, h - CAPTION_HEIGHT // 2 + 12), font, sc, (255, 255, 255), th,
                cv2.LINE_AA)
    return out


def concat_videos(parts: Sequence[str | Path | ClipPart | tuple[np.ndarray, float]], out_path: str | Path,
                  fps: float) -> int:
    """Concatenate demo clips (``FRAME_SIZE`` files, or ``ClipPart`` with pauses) and still cards
    ``(image, seconds)`` into one video."""
    writer = open_video_writer(out_path, fps, FRAME_SIZE)
    written = 0
    for part in parts:
        if isinstance(part, tuple):
            image, seconds = part
            for _ in range(int(round(seconds * fps))):
                writer.write(image)
                written += 1
            continue
        clip = part if isinstance(part, ClipPart) else ClipPart(Path(part))
        pauses = {int(round((p.at_s - clip.start_s) * fps)): p for p in clip.pauses}
        for i, frame in iter_frames(clip.path):
            if frame.shape[1::-1] != FRAME_SIZE:
                frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
            if i in pauses:
                still = caption_band(frame, pauses[i].text)
                for _ in range(int(round(pauses[i].seconds * fps))):
                    writer.write(still)
                    written += 1
    writer.release()
    to_h264(out_path)
    return written

