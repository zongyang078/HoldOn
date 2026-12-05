"""Tests for the Track 3 error breakdown and the smoothed distance copy."""

from __future__ import annotations

import numpy as np

from holdon.data.external import Distance3D
from holdon.data.wayup import Hold
from holdon.events import ContactEvent
from holdon.models.track3 import error_breakdown, hold_spacing_px, smoothed_copy


def _ev(limb, hold, start, end):
    return ContactEvent("p0_green", limb, hold, start, end, 1.0)


def test_error_breakdown_kinds():
    dist = np.full((100, 4, 3), 0.5, dtype=np.float32)
    dist[60:80, 3] = np.nan  # right foot: no body
    d = Distance3D("p0_green", "3d", ("0", "1", "2"), dist)
    gt = [_ev("left_hand", "0", 0, 19),      # matched
          _ev("right_hand", "1", 0, 19),     # predicted on hold 2 instead
          _ev("left_foot", "0", 0, 39),      # predicted too short -> timing off
          _ev("right_foot", "2", 60, 79),    # no body
          _ev("left_hand", "1", 40, 59),     # nothing predicted -> too far
          _ev("left_foot", "w", 50, 60)]     # wall push
    pred = [_ev("left_hand", "0", 0, 19), _ev("right_hand", "2", 0, 19), _ev("left_foot", "0", 0, 9),
            _ev("right_hand", "0", 70, 90)]  # right hand touches nothing then
    c = error_breakdown(pred, gt, d, 0.5)
    assert c["TP"] == 1
    assert c["FP: wrong hold"] == 1 and c["FP: right hold, timing off"] == 1 and c["FP: no contact"] == 1
    assert c["FN: another hold predicted"] == 1 and c["FN: right hold, timing off"] == 1
    assert c["FN: no body"] == 1 and c["FN: too far"] == 1 and c["FN: wall push w"] == 1


def test_smoothed_copy_and_spacing():
    dist = np.zeros((9, 4, 1), dtype=np.float32)
    dist[4, 0, 0] = 1.0
    d = Distance3D("p0_green", "3d", ("0",), dist)
    assert smoothed_copy(d, 1) is d
    assert float(smoothed_copy(d, 3).dist[4, 0, 0]) == 0.0
    holds = [Hold("0", 0, 0, 10, 10, False), Hold("1", 30, 0, 40, 10, False), Hold("2", 0, 100, 20, 120, False)]
    nearest, size = hold_spacing_px(holds)
    assert nearest == 30.0 and size == 10.0


def test_make_predictor_and_errors_report():
    from holdon.models.track3 import errors_report, make_predictor

    dist = np.ones((60, 4, 2), dtype=np.float32)
    dist[:40, 0, 0] = 0.03       # left hand on hold 0 for 1.6 s
    dist[20, 0, 0] = 0.5         # one-frame spike: split without smoothing, removed by a 3-frame median
    d = Distance3D("p0_green", "3d", ("0", "1"), dist)
    base = {"distance_threshold_m": 0.05, "assign": "nearest", "min_duration_s": 0.5, "merge_gap_frames": 0}
    predict = make_predictor({"p0_green": d}, [{**base, "smoothing_frames": 1}, {**base, "smoothing_frames": 3}])
    raw, smooth = predict("p0_green", {**base, "smoothing_frames": 1}), predict("p0_green", {**base, "smoothing_frames": 3})
    assert [(e.start_frame, e.end_frame) for e in raw] == [(0, 19), (21, 39)]
    assert [(e.start_frame, e.end_frame) for e in smooth] == [(0, 39)]

    gt = {"p0_green": [_ev("left_hand", "0", 0, 39)]}
    holds = {"p0_green": [Hold("0", 0, 0, 10, 10, False), Hold("1", 30, 0, 40, 10, False)]}
    lines = errors_report({"p0_green": raw}, gt, {"p0_green": d}, holds, 0.5, "t",
                          predictions="Synthetic", frame_size="40×10")
    text = "\n".join(lines)
    assert lines[0] == "# t" and "Synthetic, tIoU ≥0.5" in text and "40×10 video" in text
    # (0, 19) has tIoU 20 / 40 = 0.5 with the label: a match; (21, 39) is left over as a timing error.
    assert "| TP | 1 | 1 |" in text and "| FP: right hold, timing off | 1 | 1 |" in text
