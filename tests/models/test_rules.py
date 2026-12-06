"""Tests for the threshold-plus-duration contact rule and the Track 1 baseline."""

from __future__ import annotations

import numpy as np

import pytest

from holdon.data.external import Distance3D, Pose2D
from holdon.data.wayup import Hold
from holdon.models.rules import (
    contact_masks, events_from_distances, smooth_distances, track1_events, track3_events,
)

NAMES = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")


def test_contact_masks_nearest_vs_all():
    dist = np.array([[0, 0, 5], [3, 1, 9], [np.nan, 8, 8]], dtype=float)
    tie = np.array([[2, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    nearest = contact_masks(dist, threshold=2, assign="nearest", tiebreak=tie)
    assert nearest.tolist() == [[False, True, False], [False, True, False], [False, False, False]]
    assert contact_masks(dist, threshold=2, assign="all")[0].tolist() == [True, True, False]


def test_events_from_distances_per_hold():
    t = 30
    dist = np.full((t, 2), 50.0)
    dist[0:15, 0] = 0
    dist[20:30, 1] = 0  # only 10 frames: dropped
    events = events_from_distances(dist, ["a", "b"], video_id="v", limb="right_foot",
                                   threshold=0, min_length=13, max_gap=0)
    assert [(e.hold_id, e.start_frame, e.end_frame, e.score) for e in events] == [("a", 0, 14, 1.0)]


def _pose(left_wrist_xy):
    t = len(left_wrist_xy)
    kpts = np.full((t, len(NAMES), 2), 500.0, dtype=np.float32)  # other limbs far from any hold
    kpts[:, 0] = left_wrist_xy
    return Pose2D(
        video_id="p0_green", model="vitpose-test", keypoint_set="coco17", keypoint_names=NAMES,
        keypoints=kpts, scores=np.ones((t, len(NAMES)), np.float32),
        bbox=np.zeros((t, 4), np.float32), num_persons=np.ones(t, np.int32),
        all_boxes=np.zeros((t, 1, 4), np.float32), route_region=np.zeros(4, np.float32),
        fps=25.0, width=720, height=1280,
    )


CFG = {
    "keypoints": "wrist_ankle",
    "min_score": {"vitpose": 0.3},
    "smoothing": {"method": "median", "window": 3, "max_gap": 2},
    "distance_px": 0,
    "assign": "nearest",
    "min_duration_s": 0.5,
    "merge_gap_frames": 0,
}


def test_track1_hold_then_pass_through():
    holds = [Hold("0", 0, 0, 20, 20, False), Hold("1", 100, 0, 120, 20, False)]
    xy = np.full((60, 2), 60.0)
    xy[5:25] = (10, 10)  # 20 frames on hold 0 -> contact
    xy[40:45] = (110, 10)  # 5 frames over hold 1 (hand passing) -> no contact
    events = track1_events(_pose(xy), holds, CFG)
    assert [(e.limb, e.hold_id, e.start_frame, e.end_frame) for e in events] == [("left_hand", "0", 5, 24)]


def test_smooth_distances_median_keeps_gaps():
    d = np.array([[0.0], [0.0], [9.0], [0.0], [np.nan], [1.0], [1.0]])
    out = smooth_distances(d, 3)
    assert out[2, 0] == 0.0                      # one-frame spike removed
    assert np.isnan(out[4, 0])                   # gap stays a gap
    assert out[5, 0] == 1.0                      # NaN neighbour ignored
    assert smooth_distances(d, 1) is not None and np.array_equal(smooth_distances(d, 1), d, equal_nan=True)
    with pytest.raises(ValueError):
        smooth_distances(d, 4)


CFG3 = {"distance_threshold_m": 0.05, "assign": "nearest", "min_duration_s": 0.5,
        "merge_gap_frames": 2, "smoothing_frames": 1}


def test_track3_events_threshold_duration_and_gaps():
    t = 60
    dist = np.full((t, 4, 2), 0.5, dtype=np.float32)
    dist[5:25, 1, 0] = 0.02          # right hand on hold 0 for 20 frames (0.8 s) -> contact
    dist[12:14, 1, 0] = np.nan       # 2 frames without a body inside it: merged
    dist[40:45, 2, 1] = 0.0          # left foot passes hold 1 for 5 frames -> too short
    d = Distance3D(video_id="p0_green", method="3d", hold_ids=("0", "1"), dist=dist)
    events = track3_events(d, CFG3, fps=25.0)
    assert [(e.limb, e.hold_id, e.start_frame, e.end_frame) for e in events] == [("right_hand", "0", 5, 24)]
    assert track3_events(d, {**CFG3, "distance_threshold_m": 0.01}, fps=25.0) == []


def test_gate_events_short_contact_rule():
    import numpy as np

    from holdon.events import ContactEvent
    from holdon.models.rules import gate_events

    def e(limb, hold, start, end):
        return ContactEvent("v", limb, hold, start, end, 1.0)

    events = [e("left_hand", "1", 0, 99),      # 4 s: long
              e("left_hand", "2", 40, 64),     # 1 s, overlaps the long contact on hold 1: neighbour flicker
              e("left_hand", "3", 200, 224),   # 1 s, isolated and still
              e("left_hand", "4", 300, 324),   # 1 s, isolated and moving
              e("left_hand", "5", 400, 404),   # 0.2 s: too short
              e("left_foot", "6", 500, 524)]   # 1 s foot contact
    speed = np.full(600, 0.05)
    speed[200:225] = 0.002
    speeds = {"left_hand": speed, "left_foot": np.zeros(600)}
    base = {"min_duration_s": 2.0}

    def kept(rule):
        return [x.hold_id for x in gate_events(events, speeds, {**base, "short_contacts": rule}, 25.0)]

    assert kept({"min_duration_s": None}) == ["1"]
    assert kept({"min_duration_s": 0.5, "limbs": "hands", "exclusive": True, "max_speed": None}) == ["1", "3", "4"]
    assert kept({"min_duration_s": 0.5, "limbs": "hands", "exclusive": False, "max_speed": None}) == ["1", "2", "3", "4"]
    assert kept({"min_duration_s": 0.5, "limbs": "hands", "exclusive": True, "max_speed": 0.01}) == ["1", "3"]
    assert kept({"min_duration_s": 0.5, "limbs": "all", "exclusive": True, "max_speed": None}) == ["6", "1", "3", "4"]
    assert [x.hold_id for x in gate_events(events, speeds, {"min_duration_s": 0.5}, 25.0)] == ["6", "1", "2", "3", "4"]


def test_track1_predictor_matches_track1_events_and_reuses_raw():
    from unittest import mock

    from holdon.models import track1_tuning

    holds = [Hold("0", 0, 0, 20, 20, False), Hold("1", 100, 0, 120, 20, False)]
    xy = np.full((80, 2), 60.0)
    xy[5:45] = (10, 10)
    xy[50:60] = (110, 10)
    pose = _pose(xy)
    configs = [{**CFG, "min_duration_s": md, "short_contacts": sc}
               for md in (0.5, 1.0) for sc in ({"min_duration_s": None}, {"min_duration_s": 0.2})]
    with mock.patch.object(track1_tuning, "track1_raw", wraps=track1_tuning.track1_raw) as raw:
        predict = track1_tuning.track1_predictor({"p0_green": pose}, {"p0_green": holds})
        for c in configs:
            assert predict("p0_green", c) == track1_events(pose, holds, c)
    assert raw.call_count == 1  # duration and short-contact settings reuse one raw decode
