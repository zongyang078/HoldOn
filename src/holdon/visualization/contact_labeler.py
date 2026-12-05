"""Interactive OpenCV tool for labeling limb-hold contact events in one Kilter clip.

Layout: video frame with the route's hold boxes (left), event list and status (right), one timeline
row per limb (bottom). Workflow: step through the clip; when a limb touches a hold, pick the limb
(1-4), click the hold (or press w for the wall) and press i; when it lets go, pick the limb and press
o. Pressing i again for a limb that is still on a hold closes the old contact one frame earlier, so
hand-to-hand moves need one key press. Every edit is saved to the CSV immediately.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from holdon.data.kilter import HoldBox
from holdon.data.kilter_labels import LIMB_KEYS, WALL_HOLD_ID, LabelEvent, LabelStore
from holdon.visualization.hold_annotator import ROLE_COLORS

LIMB_COLORS: dict[str, tuple[int, int, int]] = {  # BGR; kept apart from the hold role colors
    "lh": (40, 40, 255),     # red
    "rh": (255, 255, 255),   # white
    "lf": (0, 110, 255),     # orange
    "rf": (200, 40, 110),    # violet
}
PANEL_W = 340
ROW_H = 16
TIMELINE_ROW_H = 14
ZOOM_SIZE = PANEL_W - 12        # side of the zoom view in the panel (px)
ZOOM_CONTEXT = 3.0              # zoom crop side = this x the larger side of the hold box
ZOOM_MIN_CROP = 120             # smallest crop side in full-resolution pixels
KEY_ESC = 27
HELP = [
    "a/d  -1/+1 frame    A/D  -10/+10",
    "space play/pause    click timeline: seek",
    "1 lh  2 rh  3 lf  4 rf   (limb)",
    "click box: hold     w: wall",
    "i  contact starts here (limb+hold)",
    "o  contact ends here (limb)",
    "h  occlusion on/off (selected, else open)",
    "H  clear occlusion of selected",
    "click list: select   g: go to its start",
    "[ / ]  set start / end of selected",
    "x delete selected   u undo",
    "v  hide/show boxes  z  zoom on hold",
    "q  save and quit",
]


def _corner_ticks(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
                  color: tuple[int, int, int], length: int = 6) -> None:
    """Draw the four corners of the rectangle ``p1``-``p2`` only (leaves its edges free)."""
    (x1, y1), (x2, y2) = p1, p2
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * length, y), color, 1)
        cv2.line(img, (x, y), (x, y + dy * length), color, 1)


class FrameSource:
    """Random access to video frames, fast for sequential reads, with a small cache."""

    def __init__(self, path: str | Path, scale: float, cache_size: int = 120) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise OSError(f"Cannot open {path}")
        self.num_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.scale = scale
        self._next = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._full: tuple[int, np.ndarray] | None = None  # last decoded frame at full resolution

    def _decode(self, index: int) -> np.ndarray:
        if index != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            raise IndexError(f"frame {index} not readable")
        self._next = index + 1
        self._full = (index, frame)
        return frame

    def get_full(self, index: int) -> np.ndarray:
        """Frame ``index`` at full resolution (only the last decoded one is kept)."""
        if self._full is not None and self._full[0] == index:
            return self._full[1]
        return self._decode(index)

    def get(self, index: int) -> np.ndarray:
        """Frame ``index`` resized by ``scale`` (BGR)."""
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        frame = self._decode(index)
        frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self._cache[index] = frame
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame

    def release(self) -> None:
        """Close the video."""
        self.cap.release()


class ContactLabeler:
    """Label one clip; ``save`` is called with the store after every edit."""

    def __init__(self, frames: FrameSource, holds: list[HoldBox], store: LabelStore, title: str,
                 save: Callable[[LabelStore], None], fps: float = 25.0) -> None:
        self.frames = frames
        self.holds = holds  # list index = hold id
        self.store = store
        self.title = title
        self.save = save
        self.fps = fps
        self.frame = 0
        self.limb = "rh"
        self.hold: str | None = None
        self.selected: LabelEvent | None = None
        self.playing = False
        self.message = "pick a limb (1-4), click a hold, press i"
        self.quit_armed = False
        self.show_boxes = True
        self.zoom = False
        h, w = frames.get(0).shape[:2]
        self.video_w, self.video_h = w, h
        self.timeline_h = TIMELINE_ROW_H * len(LIMB_KEYS) + 12
        self._list_rows: list[tuple[int, LabelEvent]] = []

    # --- geometry --------------------------------------------------------------------------------

    def _to_video(self, x: int, y: int) -> tuple[float, float]:
        return x / self.frames.scale, y / self.frames.scale

    def _hold_at(self, x: int, y: int) -> str | None:
        fx, fy = self._to_video(x, y)
        hits = [(abs(b.x2 - b.x1) * abs(b.y2 - b.y1), i) for i, b in enumerate(self.holds) if b.contains(fx, fy)]
        return str(min(hits)[1]) if hits else None

    def _frame_at_timeline(self, x: int) -> int:
        n = self.frames.num_frames
        return int(np.clip(round(x / max(1, self.video_w - 1) * (n - 1)), 0, n - 1))

    # --- rendering -------------------------------------------------------------------------------

    def _draw_video(self) -> np.ndarray:
        img = self.frames.get(self.frame).copy()
        s = self.frames.scale
        active = self.store.active_at(self.frame)
        touched: dict[str, list[str]] = {}
        for e in active:
            touched.setdefault(e.hold, []).append(e.limb)
        for i, b in enumerate(self.holds if self.show_boxes else []):
            # Markings sit outside the hold box so they never cover the limb-hold boundary.
            hid = str(i)
            p1, p2 = (int(b.x1 * s), int(b.y1 * s)), (int(b.x2 * s), int(b.y2 * s))
            color = ROLE_COLORS.get(b.role, (200, 200, 200))
            cv2.rectangle(img, p1, p2, color, 1)
            if hid in touched:
                lc = LIMB_COLORS[touched[hid][0]]
                cv2.rectangle(img, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), lc, 1)
                cv2.putText(img, "+".join(touched[hid]), (p1[0], p2[1] + 16), 0, 0.45, lc, 1)
            if hid == self.hold:
                _corner_ticks(img, (p1[0] - 6, p1[1] - 6), (p2[0] + 6, p2[1] + 6), (255, 255, 255))
            cv2.putText(img, hid, (p1[0], p1[1] - 8), 0, 0.4, color, 1)
        wall = [e.limb for e in active if e.hold == WALL_HOLD_ID]
        t = self.frame / self.fps
        cv2.putText(img, f"frame {self.frame}/{self.frames.num_frames - 1}  {t:6.2f}s"
                    + (f"  wall: {'+'.join(wall)}" if wall else ""), (6, 18), 0, 0.5, (255, 255, 255), 1)
        return img

    def _zoom_hold(self) -> HoldBox | None:
        """Hold shown in the zoom view: the clicked hold, else the selected event's hold."""
        for hid in (self.hold, self.selected.hold if self.selected is not None else None):
            if hid is not None and hid.isdigit() and int(hid) < len(self.holds):
                return self.holds[int(hid)]
        return None

    def _draw_zoom(self, size: int = ZOOM_SIZE) -> np.ndarray:
        """Full-resolution crop around the zoom hold (``size`` px square), nothing drawn inside the hold."""
        out = np.full((size, size, 3), 40, np.uint8)
        b = self._zoom_hold()
        if b is None:
            cv2.putText(out, "click a hold to zoom", (10, size // 2), 0, 0.45, (200, 200, 200), 1)
            return out
        full = self.frames.get_full(self.frame)
        fh, fw = full.shape[:2]
        x1, y1, x2, y2 = min(b.x1, b.x2), min(b.y1, b.y2), max(b.x1, b.x2), max(b.y1, b.y2)
        side = int(max(ZOOM_MIN_CROP, ZOOM_CONTEXT * max(x2 - x1, y2 - y1)))
        side = min(side, fw, fh)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        left = int(np.clip(cx - side / 2, 0, fw - side))
        top = int(np.clip(cy - side / 2, 0, fh - side))
        crop = full[top:top + side, left:left + side]
        out = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        k = size / side
        _corner_ticks(out, (int((x1 - left) * k) - 6, int((y1 - top) * k) - 6),
                      (int((x2 - left) * k) + 6, int((y2 - top) * k) + 6), (255, 255, 255))
        return out

    def _draw_timeline(self) -> np.ndarray:
        img = np.full((self.timeline_h, self.video_w, 3), 30, np.uint8)
        n = max(1, self.frames.num_frames - 1)
        xs = lambda f: int(f / n * (self.video_w - 1))  # noqa: E731
        for r, limb in enumerate(LIMB_KEYS):
            y = 4 + r * TIMELINE_ROW_H
            cv2.putText(img, limb, (2, y + 10), 0, 0.35, (200, 200, 200), 1)
            for e in self.store.events:
                if e.limb != limb:
                    continue
                end = e.end if e.end is not None else self.frame
                color = LIMB_COLORS[limb] if e.end is not None else (180, 180, 180)
                cv2.rectangle(img, (xs(e.start), y), (max(xs(end), xs(e.start) + 1), y + 10), color, -1)
                for a, b in e.occluded:
                    cv2.rectangle(img, (xs(a), y + 6), (max(xs(b), xs(a) + 1), y + 10), (40, 40, 40), -1)
                if e is self.selected:
                    cv2.rectangle(img, (xs(e.start), y - 1), (xs(end), y + 11), (255, 255, 255), 1)
        cv2.line(img, (xs(self.frame), 0), (xs(self.frame), self.timeline_h), (255, 255, 255), 1)
        return img

    def _draw_panel(self, height: int) -> np.ndarray:
        img = np.full((height, PANEL_W, 3), 20, np.uint8)
        y = 18

        def put(text: str, color: tuple[int, int, int] = (230, 230, 230)) -> None:
            nonlocal y
            cv2.putText(img, text, (6, y), 0, 0.42, color, 1)
            y += ROW_H

        open_e = self.store.open_event(self.limb)
        put(f"limb: {self.limb}   hold: {self.hold if self.hold is not None else '-'}", LIMB_COLORS[self.limb])
        put(f"open {self.limb}: {open_e.label + ' from ' + str(open_e.start) if open_e else '-'}"
            + ("  [occluded]" if open_e and open_e.occ_start is not None else ""))
        put(self.message[:48], (120, 220, 255))
        y += 4
        for line in HELP:
            put(line, (150, 150, 150))
        y += 6
        zoom = min(ZOOM_SIZE, height // 2)
        zoom_top = height - zoom - 6
        if self.zoom:
            img[zoom_top:zoom_top + zoom, 6:6 + zoom] = self._draw_zoom(zoom)
        list_bottom = zoom_top if self.zoom else height
        events = self.store.sorted_events()
        put(f"events: {len(events)}  (open: {sum(e.end is None for e in events)})")
        self._list_rows = []
        rows_fit = max(1, (list_bottom - y) // ROW_H)
        sel = events.index(self.selected) if self.selected in events else None
        first = 0 if sel is None else max(0, min(sel - rows_fit // 2, len(events) - rows_fit))
        if sel is None:  # keep the events around the current frame in view
            near = [i for i, e in enumerate(events) if e.start <= self.frame]
            first = max(0, min((near[-1] if near else 0) - rows_fit // 2, len(events) - rows_fit))
        for e in events[first:first + rows_fit]:
            end = "..." if e.end is None else str(e.end)
            occ = f" occ{len(e.occluded)}" if e.occluded else ""
            mark = ">" if e is self.selected else " "
            color = (255, 255, 255) if e.covers(self.frame) else (170, 170, 170)
            self._list_rows.append((y, e))
            put(f"{mark}{e.label:<7}{e.start:>5}-{end:<5}{occ}", color if e.end is not None else (120, 120, 255))
        return img

    def _render(self) -> np.ndarray:
        left = np.vstack([self._draw_video(), self._draw_timeline()])
        return np.hstack([left, self._draw_panel(left.shape[0])])

    # --- input -----------------------------------------------------------------------------------

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < self.video_w and y < self.video_h:
            self.hold = self._hold_at(x, y)
            self.message = f"hold {self.hold}" if self.hold is not None else "no hold there"
        elif x < self.video_w:
            self.frame = self._frame_at_timeline(x)
        else:
            for row_y, e in self._list_rows:
                if row_y - ROW_H + 4 <= y <= row_y + 4:
                    self.selected = e
                    self.message = f"selected {e.label} {e.start}-{e.end if e.end is not None else '...'}"

    def _edit(self, fn: Callable[[], object], ok: str) -> None:
        try:
            fn()
        except ValueError as err:
            self.message = str(err)
            return
        self.message = ok
        self.save(self.store)

    def handle_key(self, key: int) -> bool:
        """Apply one key press; returns False when the tool should quit."""
        ch = chr(key) if 0 <= key < 128 else ""
        last = self.frames.num_frames - 1
        if ch not in ("q",) and key != KEY_ESC:
            self.quit_armed = False
        if ch in ("q",) or key == KEY_ESC:
            problems = self.store.problems()
            if problems and not self.quit_armed:
                self.quit_armed = True
                self.message = f"{problems[0]} - q again to quit"
                return True
            return False
        if ch == "d":
            self.frame = min(last, self.frame + 1)
        elif ch == "a":
            self.frame = max(0, self.frame - 1)
        elif ch == "D":
            self.frame = min(last, self.frame + 10)
        elif ch == "A":
            self.frame = max(0, self.frame - 10)
        elif ch == " ":
            self.playing = not self.playing
        elif ch in "1234" and ch:
            self.limb = LIMB_KEYS[int(ch) - 1]
            self.message = f"limb {self.limb}"
        elif ch == "w":
            self.hold = WALL_HOLD_ID
            self.message = "hold w (wall)"
        elif ch == "i":
            self.selected = None  # h then applies to the new open contact
            if self.hold is None:
                self.message = "click a hold first"
            else:
                limb, hold, f = self.limb, self.hold, self.frame
                self._edit(lambda: self.store.start(limb, hold, f), f"{limb} {hold} starts at {f}")
        elif ch == "o":
            self.selected = None
            limb, f = self.limb, self.frame
            self._edit(lambda: self.store.end(limb, f), f"{limb} ends at {f}")
        elif ch == "h":
            limb, f = self.limb, self.frame
            sel = self.selected if self.selected is not None and self.selected in self.store.events else None
            self._edit(lambda: self.store.toggle_occlusion(limb, f, sel),
                       f"{(sel.label if sel else limb)} occlusion toggled at {f}")
        elif ch == "H" and self.selected is not None:
            e = self.selected
            self._edit(lambda: self.store.clear_occlusion(e), f"{e.label} occlusion cleared")
        elif ch == "[" and self.selected is not None:
            e, f = self.selected, self.frame
            self._edit(lambda: self.store.set_start(e, f), f"start -> {f}")
        elif ch == "]" and self.selected is not None:
            e, f = self.selected, self.frame
            self._edit(lambda: self.store.set_end(e, f), f"end -> {f}")
        elif ch == "x" and self.selected is not None:
            e = self.selected
            self.selected = None
            self._edit(lambda: self.store.delete(e), "deleted")
        elif ch == "v":
            self.show_boxes = not self.show_boxes
            self.message = "boxes shown" if self.show_boxes else "boxes hidden (v to show)"
        elif ch == "z":
            self.zoom = not self.zoom
            self.message = "zoom on" if self.zoom else "zoom off"
        elif ch == "g" and self.selected is not None:
            self.frame = self.selected.start
        elif ch == "u":
            if self.store.undo():
                self.selected = None
                self.save(self.store)
                self.message = "undone"
        return True

    def run(self) -> None:
        """Show the window until the user quits."""
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self._on_mouse)
        delay = max(1, int(1000 / self.fps))
        try:
            while True:
                cv2.imshow(self.title, self._render())
                key = cv2.waitKey(delay if self.playing else 30)
                if self.playing:
                    if self.frame >= self.frames.num_frames - 1:
                        self.playing = False
                    else:
                        self.frame += 1
                if key == -1:
                    continue
                if not self.handle_key(key & 0xFF):
                    break
        finally:
            cv2.destroyWindow(self.title)
            cv2.waitKey(1)
