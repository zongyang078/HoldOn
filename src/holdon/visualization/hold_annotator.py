"""Interactive OpenCV tool: click the board outline (main panel + kicker), then draw the hold boxes.

Two steps on one frame of an empty-board clip:

1. Outline: click 6 points clockwise around the board: main panel TL, TR, hinge right, kicker
   bottom-right, kicker bottom-left, hinge left. The hinge line separates the adjustable main panel
   from the fixed kicker (bottom two hold rows), which lies in a different plane. An existing
   outline (this route or the previous one) is shown and can be accepted with Enter.
   The kicker is wider than the main panel, so its points are taken at the main panel's width:
   hinge points = where the main panel's side edges meet the hinge, kicker bottom points = straight
   below them on the kicker's bottom edge (the kicker is assumed as wide as the main panel).
2. Holds: the view zooms to the board. Drag a box around each lit hold; the number keys pick the
   role of the next box (and of the selected box). Click a box to select it.

Manual boxes are the ground truth for the LED-colour hold detection (M6), so nothing is pre-filled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from holdon.data.kilter import HOLD_ROLES, OUTLINE_NAMES, HoldBox, assign_panels, split_outline

ROLE_COLORS: dict[str, tuple[int, int, int]] = {  # BGR
    "start": (0, 200, 0),
    "any": (255, 200, 0),
    "finish": (255, 0, 255),
    "foot": (0, 200, 255),
}
KEY_ENTER = (10, 13)
KEY_ESC = 27

HELP_CORNERS = ("OUTLINE: click clockwise TL, TR, hinge R, kicker BR, kicker BL, hinge L "
                "(hinge = main panel edge at the hinge; kicker B* straight below it) | "
                "u undo | r reset | Enter accept | q quit")
HELP_HOLDS = ("HOLDS: drag=new box  click=select | 1 start 2 any 3 finish 4 foot | "
              "x delete | u undo | b back to outline | Enter save | q quit")


@dataclass
class View:
    """Maps between frame pixels and display pixels (crop offset + uniform scale)."""

    x0: float
    y0: float
    scale: float

    def to_display(self, x: float, y: float) -> tuple[int, int]:
        """Frame -> display coordinates."""
        return int(round((x - self.x0) * self.scale)), int(round((y - self.y0) * self.scale))

    def to_frame(self, x: float, y: float) -> tuple[float, float]:
        """Display -> frame coordinates."""
        return x / self.scale + self.x0, y / self.scale + self.y0


def fit_view(
    frame_shape: tuple[int, ...], max_height: int,
    region: tuple[float, float, float, float] | None = None,
) -> tuple[View, tuple[float, float, float, float]]:
    """View and clipped crop showing ``region`` (x1, y1, x2, y2; whole frame if None) at most ``max_height`` tall."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = region if region is not None else (0, 0, w, h)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return View(x1, y1, min(1.0, max_height / (y2 - y1)) if y2 > y1 else 1.0), (x1, y1, x2, y2)


@dataclass
class _State:
    corners: list[tuple[float, float]]
    holds: list[HoldBox]
    role: str = "any"
    selected: int | None = None
    drag_start: tuple[float, float] | None = None
    drag_now: tuple[float, float] | None = None
    history: list[str] = field(default_factory=list)


class HoldAnnotator:
    """Run the two-step annotation on one frame; returns the 6-point outline and holds, or None if quit."""

    def __init__(self, frame: np.ndarray, title: str, max_height: int = 900,
                 corners: list[tuple[float, float]] | None = None,
                 holds: list[HoldBox] | None = None) -> None:
        self.frame = frame
        self.title = title
        self.max_height = max_height
        self.s = _State(corners=list(corners or []), holds=list(holds or []))
        self.step = "corners"
        self.view, self.crop = fit_view(frame.shape, max_height)

    # --- rendering -------------------------------------------------------------------------------

    def _render(self) -> np.ndarray:
        x1, y1, x2, y2 = (int(v) for v in self.crop)
        img = self.frame[y1:y2, x1:x2]
        img = cv2.resize(img, None, fx=self.view.scale, fy=self.view.scale, interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        v = self.view
        if self.step == "corners":
            pts = [v.to_display(*c) for c in self.s.corners]
            for i, p in enumerate(pts):
                cv2.circle(img, p, 6, (0, 0, 255), -1)
                cv2.putText(img, OUTLINE_NAMES[i], (p[0] + 8, p[1] - 8), 0, 0.6, (0, 0, 255), 2)
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts)], len(pts) == 6, (0, 0, 255), 2)
            if len(pts) == 6:  # hinge line
                cv2.line(img, pts[2], pts[5], (0, 0, 255), 1)
            help_text = HELP_CORNERS
        else:
            for quad in split_outline(self.s.corners).values():
                cv2.polylines(img, [np.array([v.to_display(*c) for c in quad])], True, (0, 0, 255), 1)
            order = {id(h): i for i, h in enumerate(sort_holds_keep_identity(self.s.holds))}
            for k, h in enumerate(self.s.holds):
                b = h.normalized()
                p1, p2 = v.to_display(b.x1, b.y1), v.to_display(b.x2, b.y2)
                thick = 3 if k == self.s.selected else 1
                cv2.rectangle(img, p1, p2, ROLE_COLORS[h.role], thick)
                cv2.putText(img, str(order[id(h)]), (p1[0], p1[1] - 3), 0, 0.45, ROLE_COLORS[h.role], 1)
            if self.s.drag_start and self.s.drag_now:
                cv2.rectangle(img, v.to_display(*self.s.drag_start), v.to_display(*self.s.drag_now),
                              ROLE_COLORS[self.s.role], 1)
            counts = " ".join(f"{r}:{sum(h.role == r for h in self.s.holds)}" for r in HOLD_ROLES)
            help_text = f"{HELP_HOLDS} | next role: {self.s.role} | {counts}"
            if not self.s.holds and getattr(self, "_confirm_empty", False):
                help_text = "NO HOLDS DRAWN - drag boxes around the lit holds, or press Enter again to save none | " + help_text
        words, line, lines = help_text.split(" "), "", []
        for wd in words:  # wrap to the window width
            if cv2.getTextSize(line + " " + wd, 0, 0.4, 1)[0][0] > img.shape[1] - 8:
                lines.append(line)
                line = wd
            else:
                line = f"{line} {wd}".strip()
        lines.append(line)
        bar = np.zeros((16 * len(lines) + 6, img.shape[1], 3), np.uint8)
        for i, ln in enumerate(lines):
            cv2.putText(bar, ln, (4, 16 * (i + 1)), 0, 0.4, (255, 255, 255), 1)
        self._bar_h = bar.shape[0]
        return np.vstack([bar, img])

    # --- input -----------------------------------------------------------------------------------

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        fx, fy = self.view.to_frame(x, y - getattr(self, "_bar_h", 0))
        if self.step == "corners":
            if event == cv2.EVENT_LBUTTONDOWN and len(self.s.corners) < 6:
                self.s.corners.append((fx, fy))
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.s.drag_start, self.s.drag_now = (fx, fy), (fx, fy)
        elif event == cv2.EVENT_MOUSEMOVE and self.s.drag_start:
            self.s.drag_now = (fx, fy)
        elif event == cv2.EVENT_LBUTTONUP and self.s.drag_start:
            (sx, sy), self.s.drag_start, self.s.drag_now = self.s.drag_start, None, None
            if abs(fx - sx) * self.view.scale < 4 and abs(fy - sy) * self.view.scale < 4:
                hits = [k for k, h in enumerate(self.s.holds) if h.contains(fx, fy)]
                self.s.selected = hits[-1] if hits else None
            else:
                self.s.holds.append(HoldBox(int(sx), int(sy), int(fx), int(fy), self.s.role).normalized())
                self.s.selected = len(self.s.holds) - 1

    def _enter_holds(self) -> None:
        xs = [c[0] for c in self.s.corners]
        ys = [c[1] for c in self.s.corners]
        margin = 0.04 * (max(ys) - min(ys))
        region = (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
        self.view, self.crop = fit_view(self.frame.shape, self.max_height, region)
        self.step = "holds"
        self._confirm_empty = False

    def run(self) -> tuple[list[tuple[float, float]], list[HoldBox]] | None:
        """Show the window until saved (Enter in step 2) or quit (q / Esc)."""
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self._on_mouse)
        try:
            while True:
                cv2.imshow(self.title, self._render())
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), KEY_ESC):
                    return None
                if self.step == "corners":
                    if key == ord("u") and self.s.corners:
                        self.s.corners.pop()
                    elif key == ord("r"):
                        self.s.corners.clear()
                    elif key in KEY_ENTER and len(self.s.corners) == 6:
                        self._enter_holds()
                    continue
                if ord("1") <= key <= ord(str(len(HOLD_ROLES))):
                    self.s.role = HOLD_ROLES[key - ord("1")]
                    if self.s.selected is not None:
                        self.s.holds[self.s.selected].role = self.s.role
                elif key == ord("x") and self.s.selected is not None:
                    self.s.holds.pop(self.s.selected)
                    self.s.selected = None
                elif key == ord("u") and self.s.holds:
                    self.s.holds.pop()
                    self.s.selected = None
                elif key == ord("b"):
                    self.step = "corners"
                    self.view, self.crop = fit_view(self.frame.shape, self.max_height)
                elif key in KEY_ENTER:
                    if not self.s.holds and not self._confirm_empty:
                        self._confirm_empty = True  # an empty save is almost always a slip
                        continue
                    return self.s.corners, assign_panels(self.s.holds, self.s.corners)
        finally:
            cv2.destroyWindow(self.title)
            cv2.waitKey(1)


def sort_holds_keep_identity(holds: list[HoldBox]) -> list[HoldBox]:
    """Same order as ``kilter.sort_holds`` but returns the original objects (for live id display)."""
    return sorted(holds, key=lambda h: (-(min(h.y1, h.y2) + max(h.y1, h.y2)) / 2, min(h.x1, h.x2)))
