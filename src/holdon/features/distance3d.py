"""3D limb-to-hold distances (core of Track 3, input to Track 2).

Inputs: the WHAM files of the 3D line (external/wham/README.md: hand and foot SMPL vertices in the
camera frame, metres) and the wall pose from the bolt holes (``holdon.preprocessing.homography``),
both with the same focal length. Output: the distance files of docs/interfaces.md section 6.

Model (recorded in each version's MANIFEST):

- **Limb:** its SMPL contact vertices (palm and fingers; sole, heel and toes). The limb-to-hold distance
  is the smallest distance over these vertices.
- **Hold:** its image box mapped onto the wall plane through the wall pose: a flat quadrilateral at
  wall ``z = 0``.
- **Distance:** Euclidean distance from a vertex to that quadrilateral. Points behind the wall plane
  (seen from the camera) count as being at the wall, so the distance is 0 when a vertex is inside the
  hold's outline at or behind the wall.

**Depth anchoring.** WHAM's absolute depth is biased: on The Way Up it places the body 0.3-0.6 m
behind the wall plane, so the limbs land on holds above the touched ones. Scaling a frame's body about
the camera centre (``X -> s X``) keeps every 2D projection and WHAM's relative depths (up to the factor
``s``); only the absolute depth changes. ``anchor_scales`` picks ``s`` per frame:

- ``"torso"`` (used, ``configs/track3.yaml``): the pelvis is placed ``offset_m`` (0.20 m) in front of
  the wall plane.
- ``"limbs"``: the ``k``-th closest limb to the wall is placed ``offset_m`` in front of it (label-free
  alternative; weaker on The Way Up because WHAM tends to put the hands behind the torso's plane).
- ``"none"``: WHAM's depth unchanged.

The scales can be median-filtered over ``smooth_frames`` inside each run of valid frames (no gain on
The Way Up). Comparison: ``scripts/check_depth_anchor.py`` → ``results/tables/track3_depth_anchor.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from holdon.data.external import DISTANCE3D_FORMAT_VERSION
from holdon.data.wayup import Hold
from holdon.events import LIMBS
from holdon.preprocessing.homography import WallPose, apply_homography, image_to_wall_homography

WHAM_FORMAT_VERSION = 1


@dataclass(frozen=True)
class WhamOutput:
    """The parts of one WHAM file (external/wham/run_wham.py) that Track 3 uses."""

    video_id: str
    focal_length: float
    width: int
    height: int
    valid: np.ndarray  # (T,) bool
    limb_points: dict[str, np.ndarray]  # limb -> (T, V_limb, 3) camera frame, metres, NaN if not valid
    reproj_err_px: np.ndarray  # (T,)
    joints: np.ndarray | None = None  # (T, 24, 3) SMPL joints, camera frame, metres (joint 0 = pelvis)

    @property
    def num_frames(self) -> int:
        """Number of video frames covered."""
        return int(self.valid.shape[0])


def load_wham(path: str | Path) -> WhamOutput:
    """Load one ``<video_id>.npz`` written by external/wham/run_wham.py."""
    with np.load(Path(path), allow_pickle=False) as d:
        version = int(d["format_version"])
        if version != WHAM_FORMAT_VERSION:
            raise ValueError(f"{path}: WHAM format_version {version}, expected {WHAM_FORMAT_VERSION}")
        limbs = tuple(str(x) for x in d["limbs"])
        if limbs != LIMBS:
            raise ValueError(f"{path}: limbs {limbs}, expected {LIMBS}")
        verts = d["limb_verts"].astype(np.float64)
        bounds = np.r_[0, np.cumsum(d["limb_vertex_counts"])]
        points = {limb: verts[:, bounds[i]:bounds[i + 1]] for i, limb in enumerate(LIMBS)}
        return WhamOutput(
            video_id=str(d["video_id"]),
            focal_length=float(d["focal_length"]),
            width=int(d["width"]),
            height=int(d["height"]),
            valid=d["valid"].astype(bool),
            limb_points=points,
            reproj_err_px=d["reproj_err_px"].astype(np.float32),
            joints=d["joints"].astype(np.float64) if "joints" in d else None,
        )


# --------------------------------------------------------------------------- depth anchoring

ANCHOR_METHODS = ("none", "limbs", "torso")
PELVIS = 0  # SMPL joint index


def _scale_for_offset(depth_along_normal: np.ndarray, pose: WallPose, offset_m: float) -> np.ndarray:
    """Scale ``s`` that moves a camera-frame point with ``side * (n . X) = depth_along_normal`` to
    ``offset_m`` in front of the wall (``n`` = wall normal in the camera frame)."""
    n, side = pose.R[:, 2], pose.camera_side()
    # wall z of s X is s (n . X) - n . t; on the camera side its sign is ``side``.
    with np.errstate(invalid="ignore", divide="ignore"):
        return (offset_m + side * float(n @ pose.t)) / depth_along_normal


def _median_filter_runs(values: np.ndarray, size: int) -> np.ndarray:
    """Median filter of width ``size`` (odd) applied separately to each run of finite values."""
    out = values.copy()
    if size <= 1:
        return out
    half = size // 2
    finite = np.isfinite(values)
    idx = np.flatnonzero(finite)
    if not len(idx):
        return out
    breaks = np.flatnonzero(np.diff(idx) > 1)
    for run in np.split(idx, breaks + 1):
        seg = values[run]
        padded = np.pad(seg, half, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded, size)
        out[run] = np.median(win, axis=1)
    return out


def anchor_scales(wham: WhamOutput, pose: WallPose, method: str = "torso", offset_m: float = 0.2,
                  k: int = 3, smooth_frames: int = 1) -> np.ndarray:
    """(T,) per-frame body scale about the camera centre that anchors WHAM's depth to the wall.

    See the module docstring. ``s = 1`` for ``method="none"``; NaN where WHAM has no body.
    """
    if method not in ANCHOR_METHODS:
        raise ValueError(f"anchor method {method!r}, expected one of {ANCHOR_METHODS}")
    t_len = wham.num_frames
    if method == "none":
        return np.where(wham.valid, 1.0, np.nan)
    n, side = pose.R[:, 2], pose.camera_side()
    if method == "torso":
        if wham.joints is None:
            raise ValueError(f"{wham.video_id}: torso anchoring needs the SMPL joints")
        depth = side * (wham.joints[:, PELVIS] @ n)  # (T,)
    else:
        if not 1 <= k <= len(LIMBS):
            raise ValueError(f"k must be in 1..{len(LIMBS)}, got {k}")
        # For s > 0 the order of points by wall z does not depend on s, so the k-th closest limb
        # (closest vertex per limb) can be found before scaling.
        per_limb = np.stack([np.min(side * (wham.limb_points[l] @ n), axis=1) for l in LIMBS], axis=1)
        depth = np.sort(per_limb, axis=1)[:, k - 1]  # NaN rows stay NaN
    s = _scale_for_offset(depth, pose, offset_m)
    s = np.where(wham.valid & np.isfinite(s) & (s > 0), s, np.nan)
    assert s.shape == (t_len,)
    return _median_filter_runs(s, smooth_frames)


def scale_wham(wham: WhamOutput, scales: np.ndarray) -> WhamOutput:
    """WHAM output with every frame's body scaled about the camera centre by ``scales`` (T,)."""
    f = scales[:, None, None]
    return WhamOutput(
        video_id=wham.video_id, focal_length=wham.focal_length, width=wham.width, height=wham.height,
        valid=wham.valid & np.isfinite(scales),
        limb_points={l: p * f for l, p in wham.limb_points.items()},
        reproj_err_px=wham.reproj_err_px,
        joints=None if wham.joints is None else wham.joints * f,
    )


def hold_polygons(holds: Sequence[Hold], img_to_wall: np.ndarray) -> np.ndarray:
    """(H, 4, 2) hold boxes mapped to wall (x, y) metres; corners in image order TL, TR, BR, BL."""
    corners = np.array([[(h.x1, h.y1), (h.x2, h.y1), (h.x2, h.y2), (h.x1, h.y2)] for h in holds], dtype=np.float64)
    return apply_homography(img_to_wall, corners)


def point_polygon_distance(points: np.ndarray, polygons: np.ndarray) -> np.ndarray:
    """In-plane distance from points (N, 2) to convex polygons (H, C, 2); 0 inside. Returns (N, H)."""
    p = points[:, None, None, :]  # (N, 1, 1, 2)
    a = polygons[None]  # (1, H, C, 2)
    b = np.roll(polygons, -1, axis=1)[None]
    ab = b - a
    ap = p - a
    u = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    edge_dist = np.linalg.norm(ap - u[..., None] * ab, axis=-1).min(axis=-1)  # (N, H)
    cross = ab[..., 0] * ap[..., 1] - ab[..., 1] * ap[..., 0]  # (N, H, C)
    inside = (cross >= 0).all(-1) | (cross <= 0).all(-1)
    return np.where(inside, 0.0, edge_dist)


def limb_hold_distance(points_wall: np.ndarray, polygons: np.ndarray, side: float, chunk: int = 128) -> np.ndarray:
    """(T, H) smallest distance from a limb's vertices (T, V, 3) in wall coordinates to each hold.

    ``side`` is the sign of wall z on the camera's side; points on the far side count as z = 0.
    Frames whose vertices are NaN give NaN.
    """
    t_len, v_len, _ = points_wall.shape
    out = np.full((t_len, len(polygons)), np.nan)
    for s in range(0, t_len, chunk):
        block = points_wall[s:s + chunk]
        ok = ~np.isnan(block).any(axis=(1, 2))
        if not ok.any():
            continue
        pts = block[ok].reshape(-1, 3)
        dxy = point_polygon_distance(pts[:, :2], polygons)  # (n*V, H)
        dz = np.maximum(side * pts[:, 2], 0.0)[:, None]
        d = np.sqrt(dxy ** 2 + dz ** 2).reshape(-1, v_len, len(polygons)).min(axis=1)
        out[s:s + chunk][ok] = d
    return out


def rays_to_wall(points_cam: np.ndarray, pose: WallPose) -> np.ndarray:
    """Move every camera-frame point along its viewing ray onto the wall plane (the 2.5D fallback)."""
    n = pose.R[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = float(n @ pose.t) / (points_cam @ n)
    return points_cam * s[..., None]


def compute_distance3d(wham: WhamOutput, pose: WallPose, holds: Sequence[Hold], method: str = "3d",
                       anchor: dict | None = None) -> np.ndarray:
    """(T, 4, H) limb-to-hold distances in metres for one video (NaN where WHAM has no body).

    ``method="3d"``: WHAM's body, first depth-anchored with ``anchor_scales(**anchor)`` if ``anchor`` is
    given. ``method="2.5d"``: every limb vertex is moved along its viewing ray onto the wall, so only its
    2D projection counts (in-plane distance).
    """
    return compute_distance3d_planes(wham, [pose], [0] * len(holds), holds, method=method, anchor=anchor)


def compute_distance3d_planes(wham: WhamOutput, planes: Sequence[WallPose], plane_of_hold: Sequence[int],
                              holds: Sequence[Hold], method: str = "3d", anchor: dict | None = None,
                              anchor_plane: int = 0) -> np.ndarray:
    """(T, 4, H) distances for a wall made of several planes (e.g. the Kilter main panel and kicker).

    Each hold is a quadrilateral on its own plane (``plane_of_hold[h]`` indexes ``planes``) and its
    distance uses that plane's pose, including the rule that points behind the plane count as on it.
    The depth anchor (and the 2.5D projection) use ``planes[anchor_plane]``, the plane the climber
    faces. With one plane this is ``compute_distance3d``.
    """
    if len(plane_of_hold) != len(holds):
        raise ValueError(f"{len(plane_of_hold)} plane indices for {len(holds)} holds")
    for pose in planes:
        if abs(pose.K[0, 0] - wham.focal_length) > 0.5:
            raise ValueError(
                f"{wham.video_id}: WHAM ran with focal {wham.focal_length:.1f} px, wall pose uses "
                f"{pose.K[0, 0]:.1f} px; rerun one of them so both use the same camera"
            )
    if method not in ("3d", "2.5d"):
        raise ValueError(f"method {method!r}, expected '3d' or '2.5d'")
    ref = planes[anchor_plane]
    if method == "3d" and anchor:
        wham = scale_wham(wham, anchor_scales(wham, ref, **anchor))
    plane_of_hold = np.asarray(plane_of_hold, dtype=int)
    dist = np.full((wham.num_frames, len(LIMBS), len(holds)), np.nan)
    for li, limb in enumerate(LIMBS):
        pts = wham.limb_points[limb]
        if method == "2.5d":
            pts = rays_to_wall(pts, ref)
        for pi, pose in enumerate(planes):
            idx = np.flatnonzero(plane_of_hold == pi)
            if not len(idx):
                continue
            polygons = hold_polygons([holds[i] for i in idx], image_to_wall_homography(pose))
            dist[:, li, idx] = limb_hold_distance(pose.cam_to_wall(pts), polygons, pose.camera_side())
    return dist.astype(np.float32)


@dataclass(frozen=True)
class ContactCheck:
    """How well per-frame distances pick the labelled hold (a sanity check, not the Track 3 score)."""

    frames: int  # labelled limb-frames with a hold (not ``w``) and a distance
    nearest_acc: float  # share of them whose nearest hold is the labelled one
    median_dist_m: float  # median distance to the labelled hold
    thresholds: np.ndarray  # (N,) metres
    f1: np.ndarray  # (N,) frame-level F1 of "nearest hold if within threshold" per threshold


def labelled_hold_matrix(events, num_frames: int) -> np.ndarray:
    """(T, 4) labelled hold index per frame and limb: -1 none, -2 pushing on the wall (``w``)."""
    gt = np.full((num_frames, len(LIMBS)), -1, dtype=np.int64)
    for ev in events:
        e = getattr(ev, "event", ev)
        gt[e.start_frame:e.end_frame + 1, LIMBS.index(e.limb)] = -2 if e.hold_id == "w" else int(e.hold_id)
    return gt


def contact_check(dist: np.ndarray, gt: np.ndarray,
                  thresholds: np.ndarray = np.round(np.arange(0.0, 0.605, 0.01), 2)) -> ContactCheck:
    """Compare distances (T, 4, H) with labelled holds (T, 4) from ``labelled_hold_matrix``.

    Frame-level rule per limb: the nearest hold is in contact if its distance is within the threshold.
    A frame counts as a true positive only with the labelled hold; ``w`` frames and frames without a
    distance are skipped.
    """
    known = ~np.isnan(dist).all(-1)
    use = known & (gt != -2)
    d = np.where(np.isnan(dist), np.inf, dist)
    nearest, dmin = d.argmin(-1), d.min(-1)
    contact = use & (gt >= 0)
    d_lab = np.take_along_axis(d, np.maximum(gt, 0)[..., None], -1)[..., 0][contact]
    f1 = np.empty(len(thresholds))
    for i, thr in enumerate(thresholds):
        pred = np.where(dmin <= thr, nearest, -1)
        tp = (use & (pred >= 0) & (pred == gt)).sum()
        fp = (use & (pred >= 0) & (pred != gt)).sum()
        fn = (contact & (pred != gt)).sum()
        f1[i] = 2 * tp / max(2 * tp + fp + fn, 1)
    n = int(contact.sum())
    return ContactCheck(
        frames=n,
        nearest_acc=float((nearest[contact] == gt[contact]).mean()) if n else float("nan"),
        median_dist_m=float(np.median(d_lab)) if n else float("nan"),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        f1=f1,
    )


def write_distance3d(path: str | Path, video_id: str, dist: np.ndarray, hold_ids: Sequence[str],
                     method: str = "3d") -> None:
    """Write one distance file in the format of docs/interfaces.md section 6 (atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        dist=np.asarray(dist, dtype=np.float32),
        limbs=np.array(LIMBS),
        hold_ids=np.array([str(h) for h in hold_ids]),
        video_id=np.array(video_id),
        method=np.array(method),
        format_version=np.int32(DISTANCE3D_FORMAT_VERSION),
    )
    tmp.replace(path)
