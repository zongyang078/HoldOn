"""Classical Kilter hold detection: LED colour threshold in HSV, morphology and connected components.

A lit Kilter hold shows a coloured LED ring whose colour gives its role (``holdon.data.kilter.HOLD_ROLES``:
green start, cyan any limb, pink finish, yellow feet only). Per role the frame is thresholded in HSV
inside the board outline, opened to drop specks, closed to fill each ring into one blob, and every
connected component above a minimum area becomes a hold box. Parameters: ``configs/kilter.yaml`` ->
``hold_detection``. Detected boxes are compared with the manual boxes by greedy IoU matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from holdon.data.video import read_frame, video_info
from holdon.data.wayup import Hold, load_wall_reference


@dataclass(frozen=True)
class DetectedHold:
    """One detected hold: LED role and box ``x1, y1, x2, y2`` in pixels (``x2``, ``y2`` exclusive)."""

    role: str
    box: tuple[int, int, int, int]
    area: int  # pixels of the connected component


def board_mask(shape: tuple[int, ...], outlines: Sequence[np.ndarray]) -> np.ndarray:
    """Binary ``uint8`` mask (255 inside) of the union of the convex hulls of the board outlines.

    Args:
        shape: image shape, ``(height, width, ...)``.
        outlines: corner pixels of each plane, e.g. ``WallReference.img_coords`` of the main panel and kicker.
    """
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for pts in outlines:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(np.asarray(pts)[:, :2]).astype(np.int32)), 255)
    return mask


def role_mask(image_bgr: np.ndarray, spec: Mapping[str, Any], mask: np.ndarray | None = None) -> np.ndarray:
    """Cleaned binary mask of one LED colour: HSV range, board mask, opening, then closing.

    ``spec`` holds ``hsv_low`` and ``hsv_high`` (OpenCV ranges: H 0-179, S and V 0-255), ``open_px`` and
    ``close_px`` (kernel sizes; 0 = skip).
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    out = cv2.inRange(hsv, np.array(spec["hsv_low"], np.uint8), np.array(spec["hsv_high"], np.uint8))
    if mask is not None:
        out = cv2.bitwise_and(out, mask)
    if spec.get("open_px", 0) > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((spec["open_px"],) * 2, np.uint8))
    if spec.get("close_px", 0) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spec["close_px"],) * 2)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    return out


def detect_holds(
    image_bgr: np.ndarray, cfg: Mapping[str, Any], mask: np.ndarray | None = None,
) -> list[DetectedHold]:
    """Detect lit holds in one BGR frame.

    Args:
        image_bgr: frame, ideally of the empty board (no climber in front of the LEDs).
        cfg: ``configs/kilter.yaml`` -> ``hold_detection``: ``min_area_px`` and ``roles``
            (role -> ``role_mask`` spec).
        mask: optional search mask (``board_mask``); None = whole frame.

    Returns:
        Holds sorted top to bottom, then left to right.
    """
    found = []
    for role, spec in cfg["roles"].items():
        n, _, stats, _ = cv2.connectedComponentsWithStats(role_mask(image_bgr, spec, mask))
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area >= cfg["min_area_px"]:
                found.append(DetectedHold(role, (x, y, x + w, y + h), area))
    return sorted(found, key=lambda d: (d.box[1], d.box[0]))


def detect_in_clip(
    clip: str | Path, outline_files: Sequence[str | Path], cfg: Mapping[str, Any],
) -> tuple[np.ndarray, list[DetectedHold]]:
    """Detect holds in one frame of an empty-board clip, searching inside the board outline.

    Args:
        clip: empty-board clip of the route.
        outline_files: ``*_bolt_holes.json`` of every board plane (main panel, kicker).
        cfg: ``configs/kilter.yaml`` -> ``hold_detection``; ``frame`` is ``middle`` or a frame index.

    Returns:
        The frame used and the detections.
    """
    index = video_info(clip).num_frames // 2 if cfg["frame"] == "middle" else int(cfg["frame"])
    frame = read_frame(clip, index)
    outlines = [load_wall_reference(f).img_coords for f in outline_files]
    return frame, detect_holds(frame, cfg, board_mask(frame.shape, outlines))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``x1, y1, x2, y2`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def match_holds(reference: Sequence[Sequence[float]], detected: Sequence[Sequence[float]],
                min_iou: float) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by IoU, highest first.

    Returns:
        ``(reference index, detected index, iou)`` for every pair with ``iou >= min_iou``.
    """
    pairs = sorted(((box_iou(r, d), i, j) for i, r in enumerate(reference) for j, d in enumerate(detected)),
                   reverse=True)
    used_r: set[int] = set()
    used_d: set[int] = set()
    out = []
    for iou, i, j in pairs:
        if iou < min_iou:
            break
        if i not in used_r and j not in used_d:
            used_r.add(i)
            used_d.add(j)
            out.append((i, j, iou))
    return out


def detected_as_holds(detected: Sequence[DetectedHold], reference: Sequence[Hold],
                      min_iou: float) -> list[Hold]:
    """Turn detections into ``Hold`` objects whose ids are comparable with the ground truth.

    A detection matched to a manual box takes that box's ``hold_id``; an unmatched one gets a new id
    ``d<k>`` that no label uses, so any contact predicted on it is a false positive.
    """
    ref_boxes = [(h.x1, h.y1, h.x2, h.y2) for h in reference]
    ids = {j: reference[i].hold_id for i, j, _ in match_holds(ref_boxes, [d.box for d in detected], min_iou)}
    return [Hold(ids.get(j, f"d{j}"), *d.box, d.role == "foot") for j, d in enumerate(detected)]


@dataclass
class DetectionCounts:
    """Matching outcome of one role (or all roles) on one or more frames."""

    reference: int = 0     # manual boxes
    detected: int = 0      # detected boxes
    matched: int = 0       # matched pairs (IoU >= min_iou, any role)
    role_correct: int = 0  # matched pairs whose detected role equals the manual role
    iou_sum: float = 0.0

    def add(self, other: "DetectionCounts") -> None:
        """Accumulate ``other`` into this object."""
        self.reference += other.reference
        self.detected += other.detected
        self.matched += other.matched
        self.role_correct += other.role_correct
        self.iou_sum += other.iou_sum

    @property
    def precision(self) -> float:
        """Matched / detected (0 if nothing was detected)."""
        return self.matched / self.detected if self.detected else 0.0

    @property
    def recall(self) -> float:
        """Matched / manual boxes (0 if there are none)."""
        return self.matched / self.reference if self.reference else 0.0

    @property
    def mean_iou(self) -> float:
        """Mean IoU of the matched pairs (0 if none)."""
        return self.iou_sum / self.matched if self.matched else 0.0


def score_detections(reference: Sequence[tuple[str, Sequence[float]]], detected: Sequence[DetectedHold],
                     min_iou: float) -> dict[str, DetectionCounts]:
    """Per-role counts plus ``"all"``; a pair counts for the role of its manual box.

    Args:
        reference: ``(role, box)`` of every manual hold box of the frame.
    """
    pairs = match_holds([b for _, b in reference], [d.box for d in detected], min_iou)
    roles = sorted({r for r, _ in reference} | {d.role for d in detected})
    out = {r: DetectionCounts(reference=sum(rr == r for rr, _ in reference),
                              detected=sum(d.role == r for d in detected)) for r in roles}
    for i, j, iou in pairs:
        c = out[reference[i][0]]
        c.matched += 1
        c.iou_sum += iou
        c.role_correct += detected[j].role == reference[i][0]
    total = DetectionCounts()
    for c in out.values():
        total.add(c)
    return {**out, "all": total}
