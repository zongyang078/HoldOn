"""Tests for the HSV Kilter hold detector on a tiny synthetic board image."""

from __future__ import annotations

import cv2
import numpy as np

from holdon.data.wayup import Hold
from holdon.models.hold_detection import (
    DetectedHold, board_mask, box_iou, detect_holds, detected_as_holds, match_holds, score_detections,
)

CFG = {
    "min_area_px": 30,
    "roles": {
        "start": {"hsv_low": [62, 110, 140], "hsv_high": [84, 255, 255], "open_px": 3, "close_px": 5},
        "foot": {"hsv_low": [20, 50, 115], "hsv_high": [35, 255, 255], "open_px": 3, "close_px": 5},
    },
}


def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(px[0]), int(px[1]), int(px[2])


def _board() -> np.ndarray:
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = _hsv_bgr(88, 90, 120)                                            # dull teal board
    cv2.circle(img, (40, 40), 8, _hsv_bgr(73, 200, 220), 3)                   # green ring: start
    cv2.circle(img, (110, 80), 8, _hsv_bgr(28, 100, 210), 3)                  # yellow ring: foot
    cv2.circle(img, (110, 30), 8, _hsv_bgr(28, 30, 210), 3)                   # beige, unsaturated: no hold
    img[100:102, 10:12] = _hsv_bgr(73, 200, 220)                              # green speck: noise
    return img


def test_detect_holds_finds_rings_with_roles_and_skips_noise() -> None:
    found = detect_holds(_board(), CFG)
    assert [d.role for d in found] == ["start", "foot"]  # sorted top to bottom
    assert box_iou(found[0].box, (30, 30, 51, 51)) > 0.7
    assert box_iou(found[1].box, (100, 70, 121, 91)) > 0.7


def test_board_mask_limits_the_search() -> None:
    mask = board_mask((120, 160), [np.array([[0, 0], [80, 0], [80, 120], [0, 120]])])
    assert mask[60, 40] == 255 and mask[60, 120] == 0
    assert [d.role for d in detect_holds(_board(), CFG, mask)] == ["start"]


def test_match_holds_is_greedy_one_to_one() -> None:
    ref = [(0, 0, 10, 10), (20, 0, 30, 10)]
    det = [(1, 0, 11, 10), (0, 0, 10, 10), (50, 50, 60, 60)]
    assert match_holds(ref, det, 0.3) == [(0, 1, 1.0)]  # det 0 overlaps ref 0 only, which is taken


def test_score_and_detected_as_holds() -> None:
    ref = [("start", (0, 0, 10, 10)), ("foot", (20, 0, 30, 10)), ("foot", (40, 0, 50, 10))]
    det = [DetectedHold("start", (0, 0, 10, 10), 50), DetectedHold("start", (20, 0, 30, 10), 50),
           DetectedHold("foot", (80, 80, 90, 90), 50)]
    counts = score_detections(ref, det, 0.3)
    assert (counts["all"].reference, counts["all"].detected, counts["all"].matched) == (3, 3, 2)
    assert counts["all"].role_correct == 1 and counts["foot"].recall == 0.5
    assert counts["all"].precision == 2 / 3

    holds = [Hold(str(i), *b, r == "foot") for i, (r, b) in enumerate(ref)]
    as_holds = detected_as_holds(det, holds, 0.3)
    assert [h.hold_id for h in as_holds] == ["0", "1", "d2"]
    assert [h.is_foothold for h in as_holds] == [False, False, True]
