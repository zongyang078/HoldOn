"""Overlay hold boxes, keypoints and contact state on video frames.

``contact_panel`` compares one track with the labels (Track 1 demo); ``status_panel`` compares every track
(``scripts/make_demo.py``); ``open_video_writer`` / ``to_h264`` write MP4 files.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from holdon.data.wayup import Hold
from holdon.events import LIMBS

HANDHOLD_COLOR: tuple[int, int, int] = (0, 255, 0)  # BGR
FOOTHOLD_COLOR: tuple[int, int, int] = (255, 128, 0)


def draw_holds(frame: np.ndarray, holds: Iterable[Hold], label: bool = True,
               color: tuple[int, int, int] | None = None, thickness: int = 2) -> np.ndarray:
    """Return a copy of ``frame`` with hold boxes drawn (footholds in a second colour unless ``color`` is set)."""
    out = frame.copy()
    for hold in holds:
        c = color or (FOOTHOLD_COLOR if hold.is_foothold else HANDHOLD_COLOR)
        cv2.rectangle(out, (hold.x1, hold.y1), (hold.x2, hold.y2), c, thickness)
        if label:
            cv2.putText(
                out, hold.hold_id, (hold.x1, max(hold.y1 - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA,
            )
    return out


GT_COLOR: tuple[int, int, int] = (0, 200, 255)  # BGR, ground-truth contact (orange-yellow)
PRED_COLOR: tuple[int, int, int] = (255, 0, 255)  # BGR, predicted contact (magenta)
KEYPOINT_COLOR: tuple[int, int, int] = (0, 0, 255)  # BGR, red


def draw_keypoints(
    frame: np.ndarray, points: Iterable[tuple[float, float]], color: tuple[int, int, int] = KEYPOINT_COLOR,
    radius: int = 5,
) -> np.ndarray:
    """Return a copy of ``frame`` with filled circles at the given (x, y) points; NaN points are skipped."""
    out = frame.copy()
    for x, y in points:
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(out, (int(round(x)), int(round(y))), radius, color, -1, cv2.LINE_AA)
    return out


def highlight_holds(
    frame: np.ndarray, holds: Iterable[Hold], hold_ids: Iterable[str], color: tuple[int, int, int],
    thickness: int = 4, pad: int = 0,
) -> np.ndarray:
    """Return a copy of ``frame`` with thick boxes around the holds whose id is in ``hold_ids``."""
    wanted = set(hold_ids)
    out = frame.copy()
    for hold in holds:
        if hold.hold_id in wanted:
            cv2.rectangle(out, (hold.x1 - pad, hold.y1 - pad), (hold.x2 + pad, hold.y2 + pad), color, thickness)
    return out


def contact_panel(
    width: int, gt: dict[str, str | None], pred: dict[str, str | None], header: str = "",
    limbs: Iterable[str] = ("left_hand", "right_hand", "left_foot", "right_foot"),
) -> np.ndarray:
    """White status band: one row per limb with the labeled and the predicted hold (``-`` = none).

    A row is green when both agree (same hold, or both none) and red otherwise.

    Args:
        width: band width in pixels (usually the frame width).
        gt: limb -> labeled hold id at this frame, or None.
        pred: limb -> predicted hold id at this frame, or None.
        header: optional first line, e.g. video id and time.
    """
    font, scale, step = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 26
    limbs = list(limbs)
    rows = ([header] if header else []) + [""] * len(limbs)
    band = np.full((step * len(rows) + 10, width, 3), 255, np.uint8)
    y = step
    if header:
        cv2.putText(band, header, (8, y), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
        y += step
    for limb in limbs:
        g, p = gt.get(limb), pred.get(limb)
        color = (0, 140, 0) if g == p else (0, 0, 220)
        text = f"{limb.replace('_', ' '):<10}  labeled {g or '-':>3}   Track 1 {p or '-':>3}"
        cv2.putText(band, text, (8, y), font, scale, color, 1, cv2.LINE_AA)
        y += step
    return band


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    """``#rrggbb`` -> OpenCV BGR."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


def status_panel(
    size: tuple[int, int],
    gt: Mapping[str, str | None],
    preds: Mapping[str, Mapping[str, str | None]],
    colors: Mapping[str, tuple[int, int, int]],
    header: Sequence[str] = (),
    notes: Mapping[str, str] | None = None,
    limbs: Sequence[str] = LIMBS,
    legend: Sequence[str] = (),
) -> np.ndarray:
    """White panel ``(width, height)``: per limb the labelled hold and each track's hold.

    A track's cell is green when it equals the label (same hold, or both none) and red otherwise; the
    track name is drawn in its colour. ``notes`` adds a grey line under a limb (e.g. Track 3's 3D distance);
    ``legend`` lines go at the bottom.
    """
    width, height = size
    panel = np.full((height, width, 3), 255, np.uint8)
    font, step = cv2.FONT_HERSHEY_SIMPLEX, 30
    y = 34
    for line in header:
        cv2.putText(panel, line, (14, y), font, 0.7, (0, 0, 0), 2 if line is header[0] else 1, cv2.LINE_AA)
        y += step
    y += 10
    names = list(preds)
    col = [14, 14 + int(width * 0.36)] + [14 + int(width * (0.36 + 0.16 * (i + 1))) for i in range(len(names))]
    cv2.putText(panel, "labelled", (col[1], y), font, 0.6, GT_COLOR, 2, cv2.LINE_AA)
    for i, n in enumerate(names):
        cv2.putText(panel, n.split(" - ")[0].replace("Track ", "T"), (col[2 + i], y), font, 0.6, colors[n], 2, cv2.LINE_AA)
    y += step + 6
    for limb in limbs:
        g = gt.get(limb)
        cv2.putText(panel, limb.replace("_", " "), (col[0], y), font, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(panel, g or "-", (col[1], y), font, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        for i, n in enumerate(names):
            p = preds[n].get(limb)
            color = (0, 150, 0) if p == g else (0, 0, 220)
            cv2.putText(panel, p or "-", (col[2 + i], y), font, 0.75, color, 2, cv2.LINE_AA)
        if notes and notes.get(limb):
            y += 24
            cv2.putText(panel, notes[limb], (col[0] + 10, y), font, 0.5, (110, 110, 110), 1, cv2.LINE_AA)
        y += step + 10
    if legend:
        y += 6
        for line in legend:
            cv2.putText(panel, line, (14, y), font, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
            y += 26
    return panel


def open_video_writer(path: str | Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """MPEG-4 (``mp4v``) writer, ``size = (width, height)``; see ``to_h264`` for slide-friendly files.

    OpenCV's own H.264 path is not used: on Windows it falls back to Media Foundation at ~50 Mbit/s.
    """
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV cannot write {path}")
    return writer


def to_h264(path: str | Path, crf: int = 23) -> bool:
    """Re-encode an MP4 to H.264 in place with ``ffmpeg`` from the PATH (PowerPoint, Keynote and browsers play
    it); returns False and leaves the file unchanged when ffmpeg is not installed."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return False
    path = Path(path)
    tmp = path.with_suffix(".h264.mp4")
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", str(crf), str(tmp)], check=True)
    tmp.replace(path)
    return True
