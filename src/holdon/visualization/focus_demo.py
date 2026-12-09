"""Focused demo segments: one point per clip, zoomed on the climber, readable on a slide.

Every segment is a list of 1920x1080 frames (BGR) written by ``write_frames``. Four kinds
(``scripts/assemble_demo.py``, ``configs/demo.yaml``):

- ``raw_segment``: the input video only, zoomed on the climber, with a caption ("this is all we get");
- ``terminal_segment``: a terminal card that types a command and then shows its output line by line;
- ``focus_segment``: the zoomed video with the labelled holds (orange) and each track's holds in its colour
  (``holdon.visualization.timeline.TRACK_COLORS``), and on the right a panel with each limb's hold per track
  and, for the limb in ``focus``, a four-row timeline (labelled + tracks) with a moving cursor. A time range
  can play slowed down, and pauses freeze a frame with a caption.

Text is drawn with PIL and a TrueType font (``DemoStyle``), so it is not limited to ASCII.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from holdon.data.video import iter_frames
from holdon.events import LIMBS, ContactEvent
from holdon.models.rules import LIMB_KEYPOINTS
from holdon.visualization.demo import DemoClip
from holdon.visualization.overlay import GT_COLOR, hex_to_bgr, open_video_writer, to_h264
from holdon.visualization.timeline import track_color

FRAME_SIZE: tuple[int, int] = (1920, 1080)
VIEW_WIDTH = 1240                      # zoomed video on the left; the panel takes the rest
CAPTION_HEIGHT = 96
PANEL_BG = (250, 250, 250)
INK = (30, 30, 30)
MUTED = (110, 110, 110)
GOOD = (20, 140, 40)                   # BGR of "same as labelled"
BAD = (30, 30, 210)                    # BGR of "differs from labelled"


@dataclass
class DemoStyle:
    """Fonts (TrueType paths) for the demo text; an empty path uses Pillow's built-in font."""

    font: str = ""
    bold: str = ""
    mono: str = ""
    _cache: dict = field(default_factory=dict, repr=False)

    def get(self, kind: str, size: int) -> ImageFont.FreeTypeFont:
        """The font ``kind`` ("font", "bold" or "mono") at ``size`` px."""
        key = (kind, size)
        if key not in self._cache:
            path = getattr(self, kind)
            self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size)
        return self._cache[key]


@dataclass(frozen=True)
class Slow:
    """Play source seconds ``[from_s, to_s]`` at ``factor`` speed (0.5 = half speed)."""

    from_s: float
    to_s: float
    factor: float = 0.5


@dataclass(frozen=True)
class Freeze:
    """Freeze the frame at source second ``at_s`` for ``seconds`` with ``text`` in the caption band."""

    at_s: float
    text: str
    seconds: float = 3.5


# ---------------------------------------------------------------------------- drawing helpers


def _rgb(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return bgr[2], bgr[1], bgr[0]


def draw_text(img: np.ndarray, items: Sequence[tuple[tuple[int, int], str, ImageFont.FreeTypeFont,
                                                    tuple[int, int, int]]]) -> np.ndarray:
    """Draw ``(xy, text, font, bgr colour)`` items on a BGR image with PIL; returns a new image."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, text, font, color in items:
        d.text(xy, text, font=font, fill=_rgb(color))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Greedy word wrap of ``text`` to ``width`` px."""
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if font.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def caption(img: np.ndarray, text: str, style: DemoStyle, width: int | None = None) -> np.ndarray:
    """``img`` with ``text`` in white on a dark band across the bottom of its first ``width`` columns."""
    out = img.copy()
    w = width or out.shape[1]
    h = out.shape[0]
    font = style.get("bold", 34)
    lines = wrap(text, font, w - 80)
    band_h = max(CAPTION_HEIGHT, 30 + 44 * len(lines))
    band = out[h - band_h:, :w]
    band[:] = (band * 0.18 + 12).astype(np.uint8)
    y0 = h - band_h + (band_h - 44 * len(lines)) // 2
    items = [((40, y0 + 44 * i), line, font, (255, 255, 255)) for i, line in enumerate(lines)]
    return draw_text(out, items)


def smooth_crop(clip: DemoClip, frames: range, video_size: tuple[int, int], height_frac: float,
                aspect: float, window_s: float = 1.5) -> dict[int, tuple[int, int, int, int]]:
    """Frame -> crop ``(x1, y1, x2, y2)`` that follows the climber box, smoothed over ``window_s``.

    The crop has a fixed size (``height_frac`` of the video height, width ``aspect`` times that, both clamped
    to the video) and is centred on the moving average of the climber box centre; frames without a box take
    the last known centre.
    """
    vw, vh = video_size
    ch = min(vh, int(round(vh * height_frac)))
    cw = min(vw, int(round(ch * aspect)))
    if cw == vw:
        ch = min(vh, int(round(cw / aspect)))
    centres, last = [], (vw / 2, vh / 2)
    box = clip.pose.bbox if clip.pose is not None else None
    for t in frames:
        if box is not None and t < len(box) and np.isfinite(box[t]).all():
            x1, y1, x2, y2 = box[t]
            last = ((x1 + x2) / 2, (y1 + y2) / 2)
        centres.append(last)
    c = np.array(centres, float)
    k = max(1, int(round(window_s * clip.fps)))
    kernel = np.ones(k) / k
    pad = np.pad(c, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, i], kernel, mode="valid") for i in range(2)], axis=1)
    out = {}
    for t, (cx, cy) in zip(frames, sm):
        x1 = int(np.clip(cx - cw / 2, 0, vw - cw))
        y1 = int(np.clip(cy - ch / 2, 0, vh - ch))
        out[t] = (x1, y1, x1 + cw, y1 + ch)
    return out


def zoomed_view(frame: np.ndarray, crop: tuple[int, int, int, int], size: tuple[int, int],
                clip: DemoClip | None, t: int, style: DemoStyle, tracks: Sequence[str] = (),
                keypoints: str = "fingertip_toe") -> np.ndarray:
    """The crop of ``frame`` scaled to ``size`` with labelled (orange) and track holds of frame ``t``."""
    x1, y1, x2, y2 = crop
    s = size[0] / (x2 - x1)
    img = cv2.resize(frame[y1:y2, x1:x2], size, interpolation=cv2.INTER_CUBIC)
    if clip is None:
        return img

    def box(h, pad):
        return (int((h.x1 - x1) * s) - pad, int((h.y1 - y1) * s) - pad,
                int((h.x2 - x1) * s) + pad, int((h.y2 - y1) * s) + pad)

    by_id = {h.hold_id: h for h in clip.holds}
    for h in clip.holds:  # every hold, thin
        a, b, c, d = box(h, 0)
        cv2.rectangle(img, (a, b), (c, d), (215, 215, 215), 1, cv2.LINE_AA)
    labels = []
    by_id = {str(k): v for k, v in by_id.items()}
    gt = {hid for hs in holds_at(clip.gt, t).values() for hid in hs if hid in by_id}  # wall pushes have no box
    for hid in gt:
        a, b, c, d = box(by_id[hid], 4)
        cv2.rectangle(img, (a, b), (c, d), GT_COLOR, 4, cv2.LINE_AA)
    shown = set(gt)
    for i, name in enumerate(tracks):
        color = hex_to_bgr(track_color(name))
        for hid in {h for hs in holds_at(clip.preds[name], t).values() for h in hs if h in by_id}:
            a, b, c, d = box(by_id[hid], 11 + 7 * i)
            cv2.rectangle(img, (a, b), (c, d), color, 3, cv2.LINE_AA)
            shown.add(hid)
    if clip.pose is not None:
        for names in LIMB_KEYPOINTS[keypoints].values():
            for k in names:
                xy = clip.pose.track(k)[0][t]
                if np.isfinite(xy).all():
                    cv2.circle(img, (int((xy[0] - x1) * s), int((xy[1] - y1) * s)), 5, (40, 40, 230), -1,
                               cv2.LINE_AA)
    font = style.get("bold", 26)
    for hid in shown:
        a, b, c, d = box(by_id[hid], 0)
        labels.append(((c + 22, max(0, b - 4)), str(hid), font, (255, 255, 255)))
    # a dark outline under each label keeps it readable on any wall colour
    shadow = [((x + dx, y + dy), t_, f, (0, 0, 0)) for (x, y), t_, f, _ in labels for dx, dy in
              ((-2, 0), (2, 0), (0, -2), (0, 2))]
    return draw_text(img, shadow + labels)


def holds_at(events: Sequence[ContactEvent], t: int) -> dict[str, tuple[str, ...]]:
    """Limb -> every hold id with an event covering frame ``t`` (a limb may have overlapping events)."""
    out: dict[str, set[str]] = {limb: set() for limb in LIMBS}
    for e in events:
        if e.start_frame <= t <= e.end_frame:
            out[e.limb].add(str(e.hold_id))
    key = lambda h: (0, int(h), h) if h.isdigit() else (1, 0, h)  # noqa: E731
    return {limb: tuple(sorted(v, key=key)) for limb, v in out.items()}


def _false_events(events: Sequence[ContactEvent], gt: Sequence[ContactEvent]) -> set[int]:
    """Indices of ``events`` that overlap no labelled contact of the same limb and hold."""
    out = set()
    for i, e in enumerate(events):
        if not any(g.limb == e.limb and g.hold_id == e.hold_id and g.start_frame <= e.end_frame
                   and e.start_frame <= g.end_frame for g in gt):
            out.add(i)
    return out


def side_panel(size: tuple[int, int], clip: DemoClip, t: int, tracks: Sequence[str], title: str,
               subtitle: str, focus: str | None, window: tuple[int, int], style: DemoStyle) -> np.ndarray:
    """Right-hand panel: title, each limb's hold per track (focus limb first and large), focus timeline."""
    w, h = size
    panel = np.full((h, w, 3), PANEL_BG, np.uint8)
    items = []
    y = 40
    for line in wrap(title, style.get("bold", 40), w - 70):
        items.append(((36, y), line, style.get("bold", 40), INK))
        y += 50
    for line in wrap(subtitle, style.get("font", 24), w - 70):
        items.append(((36, y + 4), line, style.get("font", 24), MUTED))
        y += 32
    y += 34

    gt = holds_at(clip.gt, t)
    preds = {n: holds_at(clip.preds[n], t) for n in tracks}
    short = {n: n.split(" - ")[0] for n in tracks}
    cols = [36, 220] + [220 + 112 * (i + 1) for i in range(len(tracks))]
    head = style.get("bold", 24)
    items.append(((cols[1], y), "labelled", head, GT_COLOR))
    for i, n in enumerate(tracks):
        items.append(((cols[2 + i], y), short[n].replace("Track ", "T"), head, hex_to_bgr(track_color(n))))
    y += 44
    limbs = [focus] + [lb for lb in LIMBS if lb != focus] if focus else list(LIMBS)
    for limb in limbs:
        big = limb == focus
        f = style.get("bold" if big else "font", 34 if big else 26)
        items.append(((cols[0], y), limb.replace("_", " "), f, INK if big else MUTED))
        items.append(((cols[1], y), ", ".join(gt[limb]) or "–", f, INK))
        for i, n in enumerate(tracks):
            p = preds[n][limb]
            fp = style.get("bold" if big else "font", (34 if big else 26) - (8 if len(p) > 1 else 0))
            items.append(((cols[2 + i], y + (5 if len(p) > 1 and big else 0)), ", ".join(p) or "–", fp,
                          GOOD if p == gt[limb] else BAD))
        y += 58 if big else 42
        if big:
            y += 8
    items.append(((36, y + 6), "green = same hold as labelled, red = different", style.get("font", 20), MUTED))
    y += 60

    if focus:
        panel = draw_text(panel, items)
        items = []
        items.append(((36, y), f"{focus.replace('_', ' ')}: contacts over this clip", style.get("bold", 24), INK))
        y += 44
        a, b = window
        x0, x1 = 150, w - 30
        rows = [("labelled", [e for e in clip.gt if e.limb == focus], GT_COLOR, set())]
        for n in tracks:
            ev = [e for e in clip.preds[n] if e.limb == focus]
            rows.append((short[n].replace("Track ", "T"), ev, hex_to_bgr(track_color(n)), _false_events(ev, clip.gt)))
        row_h = 54
        for r, (label, events, color, false) in enumerate(rows):
            ry = y + r * row_h
            items.append(((36, ry + 10), label, style.get("bold", 22), color if r else INK))
            cv2.rectangle(panel, (x0, ry + 6), (x1, ry + row_h - 10), (236, 236, 236), -1)
            px = lambda f: int(x0 + (f - a) / max(1, b - a) * (x1 - x0))  # noqa: E731
            shown = [(i, e) for i, e in enumerate(events) if e.start_frame <= b and e.end_frame >= a]
            # overlapping events of one limb (two holds at once) go into a second lane
            lanes, lane_end = {}, [-1, -1]
            for i, e in sorted(shown, key=lambda ie: ie[1].start_frame):
                k = 0 if e.start_frame > lane_end[0] else 1
                lanes[i] = k
                lane_end[k] = max(lane_end[k], e.end_frame)
            two = any(lanes.values())
            top, bottom = ry + 6, ry + row_h - 10
            lane_h = (bottom - top) // (2 if two else 1)
            font = style.get("bold", 15 if two else 20)
            label_end = [0, 0]
            for i, e in shown:
                k = lanes[i]
                s, en = max(e.start_frame, a), min(e.end_frame, b)
                y1, y2 = top + k * lane_h, top + (k + 1) * lane_h - (2 if two and k == 0 else 0)
                cv2.rectangle(panel, (px(s), y1), (px(en), y2), color, -1)
                if i in false:
                    cv2.rectangle(panel, (px(s), y1), (px(en), y2), (0, 0, 230), 3)
                if px(en) - px(s) > 30 and px(s) + 6 >= label_end[k]:  # skip labels that would overlap
                    items.append(((px(s) + 6, y1 + (1 if two else 6)), str(e.hold_id), font, (255, 255, 255)))
                    label_end[k] = px(s) + 6 + int(font.getlength(str(e.hold_id))) + 6
        cx = int(x0 + (t - a) / max(1, b - a) * (x1 - x0))
        cv2.line(panel, (cx, y - 4), (cx, y + len(rows) * row_h - 4), (0, 0, 0), 3)
        y += len(rows) * row_h + 6
        items.append(((36, y), "red outline: no labelled contact on that hold", style.get("font", 20), MUTED))
    # legend of the box colours on the video, along the bottom of the panel
    ly = h - 180
    items.append(((36, ly), "boxes on the video", style.get("bold", 22), INK))
    entries = [("labelled contact", GT_COLOR)] + [(n, hex_to_bgr(track_color(n))) for n in tracks]
    for i, (name, color) in enumerate(entries):
        ey = ly + 36 + 30 * i
        cv2.rectangle(panel, (38, ey + 3), (58, ey + 21), color, 3)
        items.append(((72, ey), name, style.get("font", 22), INK))
    return draw_text(panel, items)


# ---------------------------------------------------------------------------- segments


def _schedule(frames: range, fps: float, slow: Sequence[Slow], freezes: Sequence[Freeze]
              ) -> Iterator[tuple[int, str | None]]:
    """Output order of source frames: ``(frame, caption or None)``, with slow ranges repeated and freezes."""
    freeze_at = {int(round(f.at_s * fps)): f for f in freezes}
    acc = 0.0
    for t in frames:
        rate = next((s.factor for s in slow if s.from_s * fps <= t <= s.to_s * fps), 1.0)
        acc += 1.0 / rate
        while acc >= 1.0 - 1e-9:
            yield t, None
            acc -= 1.0
        if t in freeze_at:
            for _ in range(int(round(freeze_at[t].seconds * fps))):
                yield t, freeze_at[t].text


def focus_segment(clip: DemoClip, start_s: float, end_s: float, style: DemoStyle, title: str, subtitle: str,
                  focus: str | None = None, crop_height: float = 0.5, hint: str = "",
                  slow: Sequence[Slow] = (), freezes: Sequence[Freeze] = (),
                  tracks: Sequence[str] | None = None) -> Iterator[np.ndarray]:
    """Frames of one focused clip (see the module docstring); ``hint`` is a caption shown while playing."""
    tracks = list(tracks or clip.preds)
    a, b = int(round(start_s * clip.fps)), int(round(end_s * clip.fps))
    frames = range(a, b + 1)
    cap = cv2.VideoCapture(str(clip.video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    view = (VIEW_WIDTH, FRAME_SIZE[1])
    crops = smooth_crop(clip, frames, size, crop_height, view[0] / view[1])
    cache: dict[int, np.ndarray] = {}
    src = iter_frames(clip.video)
    for t, text in _schedule(frames, clip.fps, slow, freezes):
        if t not in cache:
            cache.clear()
            for i, frame in src:
                if i == t:
                    vimg = zoomed_view(frame, crops[t], view, clip, t, style, tracks)
                    pimg = side_panel((FRAME_SIZE[0] - VIEW_WIDTH, FRAME_SIZE[1]), clip, t, tracks, title,
                                      subtitle, focus, (a, b), style)
                    canvas = np.empty((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
                    canvas[:, :VIEW_WIDTH] = vimg
                    canvas[:, VIEW_WIDTH:] = pimg
                    cache[t] = canvas
                    break
        frame = cache[t]
        if text:
            yield caption(frame, text, style, VIEW_WIDTH)
        elif hint:
            yield caption(frame, hint, style, VIEW_WIDTH)
        else:
            yield frame


def raw_segment(clip: DemoClip, start_s: float, end_s: float, style: DemoStyle, text: str,
                crop_height: float = 1.0) -> Iterator[np.ndarray]:
    """The input video alone (no boxes), scaled to fill the frame height and centred, with ``text``."""
    a, b = int(round(start_s * clip.fps)), int(round(end_s * clip.fps))
    for t, frame in iter_frames(clip.video):
        if t < a:
            continue
        if t > b:
            break
        vh, vw = frame.shape[:2]
        ch = int(vh * crop_height)
        y0 = (vh - ch) // 2
        part = frame[y0:y0 + ch]
        w = int(round(part.shape[1] * FRAME_SIZE[1] / ch))
        img = cv2.resize(part, (w, FRAME_SIZE[1]), interpolation=cv2.INTER_AREA)
        canvas = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), 18, np.uint8)
        if w > FRAME_SIZE[0]:  # wider than the frame: keep the centre
            cut = (w - FRAME_SIZE[0]) // 2
            img, w = img[:, cut:cut + FRAME_SIZE[0]], FRAME_SIZE[0]
        x0 = (FRAME_SIZE[0] - w) // 2
        canvas[:, x0:x0 + w] = img
        yield caption(canvas, text, style)


def terminal_segment(lines: Sequence[str], style: DemoStyle, fps: float, type_s: float = 1.6,
                     line_s: float = 0.25, hold_s: float = 3.0, title: str = "") -> Iterator[np.ndarray]:
    """A dark terminal: the first line is typed out, the others appear one by one, then it holds."""
    W, H = FRAME_SIZE
    font = style.get("mono", 36)
    x0, y0, step = 150, 230, 54

    def card(n_lines: int, typed: int | None) -> np.ndarray:
        img = np.full((H, W, 3), (66, 34, 12), np.uint8)  # navy
        cv2.rectangle(img, (110, 150), (W - 110, H - 110), (90, 52, 24), -1)
        for i, c in enumerate(((95, 95, 255), (80, 190, 250), (90, 200, 120))):
            cv2.circle(img, (150 + 34 * i, 185), 10, c, -1, cv2.LINE_AA)
        items = []
        if title:
            items.append(((110, 70), title, style.get("bold", 40), (255, 255, 255)))
        for i, line in enumerate(lines[:n_lines]):
            text = line[:typed] if (i == 0 and typed is not None) else line
            color = (255, 255, 255) if line.startswith("$") else ((170, 200, 150) if line.startswith("#")
                                                                   else (235, 225, 210))
            items.append(((x0, y0 + step * i), text, font, color))
        return draw_text(img, items)

    first = lines[0]
    n_type = max(1, int(type_s * fps))
    for k in range(n_type):
        yield card(1, int(len(first) * (k + 1) / n_type))
    for n in range(2, len(lines) + 1):
        img = card(n, None)
        for _ in range(max(1, int(line_s * fps))):
            yield img
    img = card(len(lines), None)
    for _ in range(int(hold_s * fps)):
        yield img


def write_frames(segments: Sequence[Iterator[np.ndarray]], out_path: str | Path, fps: float) -> int:
    """Write every frame of ``segments`` in order to one H.264 MP4 (``FRAME_SIZE``); returns the frame count."""
    writer = open_video_writer(out_path, fps, FRAME_SIZE)
    n = 0
    for seg in segments:
        for frame in seg:
            writer.write(frame)
            n += 1
    writer.release()
    to_h264(out_path, crf=20)
    return n

