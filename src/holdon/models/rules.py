"""Threshold-plus-duration contact rules shared by Track 1 (2D overlap) and Track 3 (3D distance).

``track1_events`` applies the rule to keypoint-to-box distances in pixels, ``track3_events`` to the
limb-to-hold distance files in metres (docs/interfaces.md section 6).

The generic rule: a limb is in contact with a hold in a frame if its distance to the hold is at most
a threshold (optionally only for the nearest hold), and contact frames are turned into events that
last at least a minimum duration (``holdon.models.decoding``).
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from holdon.data.external import Distance3D, Pose2D
from holdon.data.wayup import Hold
from holdon.events import LIMBS, ContactEvent
from holdon.features.overlap2d import hold_boxes, min_distance
from holdon.features.stillness import body_scale, normalized_speed
from holdon.models.decoding import decode_events, min_frames
from holdon.preprocessing.smoothing import smooth_track

HAND_LIMBS = ("left_hand", "right_hand")
_FINGERTIPS = ("thumb4", "forefinger4", "middle_finger4", "ring_finger4", "pinky_finger4")
_FOOT = ("big_toe", "small_toe", "heel")

# Keypoints that represent each limb; the limb touches a hold if any of its points does.
LIMB_KEYPOINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "wrist_ankle": {
        "left_hand": ("left_wrist",),
        "right_hand": ("right_wrist",),
        "left_foot": ("left_ankle",),
        "right_foot": ("right_ankle",),
    },
    "fingertip_toe": {
        "left_hand": tuple(f"left_{f}" for f in _FINGERTIPS),
        "right_hand": tuple(f"right_{f}" for f in _FINGERTIPS),
        "left_foot": tuple(f"left_{f}" for f in _FOOT),
        "right_foot": tuple(f"right_{f}" for f in _FOOT),
    },
}


def contact_masks(
    dist: np.ndarray,
    threshold: float,
    assign: str = "nearest",
    tiebreak: np.ndarray | None = None,
) -> np.ndarray:
    """Per-frame contact decision for one limb against every hold.

    Args:
        dist: (T, H) limb-to-hold distances (pixels in 2D, metres in 3D); NaN = unknown.
        threshold: contact if ``dist <= threshold``.
        assign: ``"nearest"`` keeps only the closest qualifying hold per frame (a limb touches one
            hold at a time; avoids duplicate events on overlapping boxes); ``"all"`` keeps every one.
        tiebreak: optional (T, H) secondary key for equal distances (e.g. distance to box centre;
            several boxes give distance 0 when they overlap).

    Returns:
        (T, H) boolean mask.
    """
    dist = np.asarray(dist, dtype=np.float64)
    ok = np.nan_to_num(dist, nan=np.inf) <= threshold
    if assign == "all":
        return ok
    if assign != "nearest":
        raise ValueError(f"Unknown assign mode {assign!r}")
    key = np.where(ok, np.nan_to_num(dist, nan=np.inf), np.inf)
    if tiebreak is not None:
        key = key + 1e-6 * np.where(ok, np.asarray(tiebreak, dtype=np.float64), 0.0)
    best = np.argmin(key, axis=1)
    out = np.zeros_like(ok)
    rows = np.flatnonzero(ok.any(axis=1))
    out[rows, best[rows]] = True
    return out


def events_from_distances(
    dist: np.ndarray,
    hold_ids: Sequence[str],
    *,
    video_id: str,
    limb: str,
    threshold: float,
    min_length: int,
    max_gap: int,
    assign: str = "nearest",
    tiebreak: np.ndarray | None = None,
) -> list[ContactEvent]:
    """Apply the threshold rule to (T, H) distances of one limb and decode events per hold.

    The event score is the mean of ``1 / (1 + distance)`` over its contact frames, so closer and
    steadier contacts rank first in greedy matching.
    """
    masks = contact_masks(dist, threshold, assign, tiebreak)
    closeness = 1.0 / (1.0 + np.nan_to_num(np.asarray(dist, dtype=np.float64), nan=np.inf))
    events: list[ContactEvent] = []
    for h, hold_id in enumerate(hold_ids):
        if masks[:, h].any():
            events += decode_events(
                masks[:, h], video_id=video_id, limb=limb, hold_id=hold_id,
                min_length=min_length, max_gap=max_gap, frame_scores=closeness[:, h],
            )
    return events


def min_score_for(model: str, table: Mapping[str, float]) -> float:
    """Pick the keypoint confidence threshold for a pose model from ``{model prefix: threshold}``."""
    for prefix, value in table.items():
        if model.startswith(prefix):
            return float(value)
    raise KeyError(f"No min_score configured for pose model {model!r} (have {list(table)})")


def track1_raw(pose: Pose2D, holds: Sequence[Hold], cfg: Mapping[str, Any],
               ) -> tuple[list[ContactEvent], dict[str, np.ndarray]]:
    """Track 1 events before the duration filter, plus each limb's normalized speed.

    Events are decoded with a minimum length of one frame (runs are still merged across
    ``merge_gap_frames``), so ``gate_events`` applied afterwards gives exactly the events of a direct
    decode with the minimum duration. Speeds are ``holdon.features.stillness.normalized_speed`` of the
    limb's mean keypoint (climber box heights per frame).
    """
    points = LIMB_KEYPOINTS[cfg["keypoints"]]
    sm = cfg["smoothing"]
    min_score = min_score_for(pose.model, cfg["min_score"])
    boxes = hold_boxes(holds)
    hold_ids = [h.hold_id for h in holds]
    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    scale = body_scale(pose.bbox)

    events: list[ContactEvent] = []
    speeds: dict[str, np.ndarray] = {}
    for limb in LIMBS:
        tracks = []
        for name in points[limb]:
            xy, score = pose.track(name)
            tracks.append(smooth_track(xy, score, min_score=min_score, max_gap=sm["max_gap"],
                                       method=sm["method"], window=sm["window"]))
        dist = min_distance(tracks, boxes)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # frames where every keypoint is missing
            mean_xy = np.nanmean(np.stack(tracks), axis=0) if len(tracks) > 1 else tracks[0]
        speeds[limb] = normalized_speed(mean_xy, scale)
        tiebreak = np.linalg.norm(mean_xy[:, None, :] - centres[None], axis=-1)
        events += events_from_distances(
            dist, hold_ids, video_id=pose.video_id, limb=limb, threshold=cfg["distance_px"],
            min_length=1, max_gap=cfg["merge_gap_frames"], assign=cfg["assign"],
            tiebreak=np.nan_to_num(tiebreak, nan=0.0),
        )
    return events, speeds


def gate_events(events: Sequence[ContactEvent], speeds: Mapping[str, np.ndarray], cfg: Mapping[str, Any],
                fps: float) -> list[ContactEvent]:
    """Minimum-duration filter with an optional rule for short contacts (``cfg["short_contacts"]``).

    An event of at least ``min_duration_s`` is kept. With ``short_contacts.min_duration_s`` set, an
    event between that and ``min_duration_s`` is also kept if its limb is in ``short_contacts.limbs``
    (``hands`` or ``all``) and
    - ``exclusive``: it does not overlap a kept long event of the same limb on another hold (a limb
      holds one hold at a time; most false short hand contacts are a gripping hand's keypoints
      touching the neighbouring box), and
    - ``max_speed`` (optional): the median normalized speed of the limb over the event is at most this.
    """
    long_len = min_frames(cfg["min_duration_s"], fps)
    rule = cfg.get("short_contacts") or {}
    short_s = rule.get("min_duration_s")
    long_events = [e for e in events if e.end_frame - e.start_frame + 1 >= long_len]
    kept = list(long_events)
    if short_s is not None:
        short_len = min_frames(short_s, fps)
        limbs = HAND_LIMBS if rule.get("limbs", "hands") == "hands" else LIMBS
        max_speed = rule.get("max_speed")
        for e in events:
            n = e.end_frame - e.start_frame + 1
            if not short_len <= n < long_len or e.limb not in limbs:
                continue
            if rule.get("exclusive", True) and any(
                    l.limb == e.limb and l.hold_id != e.hold_id and l.start_frame <= e.end_frame
                    and e.start_frame <= l.end_frame for l in long_events):
                continue
            if max_speed is not None:
                seg = speeds[e.limb][e.start_frame : e.end_frame + 1]
                seg = seg[np.isfinite(seg)]
                if not len(seg) or float(np.median(seg)) > float(max_speed):
                    continue
            kept.append(e)
    return sorted(kept, key=lambda e: (e.limb, e.start_frame, e.hold_id))


def track1_events(pose: Pose2D, holds: Sequence[Hold], cfg: Mapping[str, Any]) -> list[ContactEvent]:
    """Track 1 baseline: a limb keypoint inside (or within ``distance_px`` of) a hold box for at
    least ``min_duration_s`` seconds is a contact; optionally shorter ones too (``short_contacts``, see
    ``gate_events``). ``cfg`` is ``configs/track1.yaml``."""
    events, speeds = track1_raw(pose, holds, cfg)
    return gate_events(events, speeds, cfg, pose.fps)


def smooth_distances(dist: np.ndarray, window: int) -> np.ndarray:
    """Running median of (T, H) distances over ``window`` frames (odd; 1 = unchanged).

    NaN frames stay NaN and are ignored inside the window, so a gap is never filled but its
    neighbours are smoothed with the valid frames only.
    """
    dist = np.asarray(dist, dtype=np.float64)
    if window <= 1:
        return dist
    if window % 2 == 0:
        raise ValueError(f"window must be odd, got {window}")
    half = window // 2
    padded = np.pad(dist, ((half, half), (0, 0)), constant_values=np.nan)
    stack = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)  # (T, H, window)
    out = np.full_like(dist, np.nan)
    ok = np.isfinite(dist)
    out[ok] = np.nanmedian(stack[ok], axis=-1)  # every row of stack[ok] has a finite centre
    return out


def track3_events(d: Distance3D, cfg: Mapping[str, Any], fps: float) -> list[ContactEvent]:
    """Track 3: the closest limb vertex within ``distance_threshold_m`` of a hold for at least
    ``min_duration_s`` seconds is a contact. ``d`` is a distance file (docs/interfaces.md section 6),
    ``cfg`` is ``configs/track3.yaml``; same rule and decoding as Track 1, in metres instead of pixels."""
    min_length = min_frames(cfg["min_duration_s"], fps)
    events: list[ContactEvent] = []
    for limb in LIMBS:
        dist = smooth_distances(d.limb(limb), int(cfg.get("smoothing_frames", 1)))
        events += events_from_distances(
            dist, d.hold_ids, video_id=d.video_id, limb=limb, threshold=cfg["distance_threshold_m"],
            min_length=min_length, max_gap=cfg["merge_gap_frames"], assign=cfg["assign"],
        )
    return sorted(events, key=lambda e: (e.limb, e.start_frame, e.hold_id))
