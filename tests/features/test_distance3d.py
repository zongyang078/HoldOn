"""Tests for 3D limb-to-hold distances on a synthetic camera, wall and body."""

from __future__ import annotations

import numpy as np
import pytest

from holdon.data.external import load_distance3d
from holdon.data.wayup import Hold
from holdon.events import LIMBS
from holdon.features import distance3d as d3
from holdon.preprocessing.homography import WallPose, camera_matrix

FOCAL, W, H = 600.0, 720, 1280


def _frontal_pose(dist: float = 2.0) -> WallPose:
    """Camera looking straight at the wall from ``dist`` m; wall origin at the image centre."""
    R = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    return WallPose(R=R, t=np.array([0.0, 0.0, dist]), K=camera_matrix(FOCAL, W, H), rms_px=0.0)


def _hold(i: int, x_m: float, y_m: float, half: float = 0.05, dist: float = 2.0) -> Hold:
    """Image box of a square hold centred at wall (x_m, y_m) seen by ``_frontal_pose``."""
    u = lambda x: W / 2 + FOCAL * x / dist  # noqa: E731
    v = lambda y: H / 2 - FOCAL * y / dist  # noqa: E731
    return Hold(str(i), round(u(x_m - half)), round(v(y_m + half)), round(u(x_m + half)), round(v(y_m - half)), False)


def test_point_polygon_distance_inside_edge_and_corner():
    square = np.array([[[0.0, 0], [1, 0], [1, 1], [0, 1]]])
    pts = np.array([[0.5, 0.5], [1.5, 0.5], [2.0, 2.0], [0.5, -0.25]])
    d = d3.point_polygon_distance(pts, square)[:, 0]
    np.testing.assert_allclose(d, [0.0, 0.5, np.sqrt(2), 0.25])
    # Orientation of the polygon does not matter.
    np.testing.assert_allclose(d3.point_polygon_distance(pts, square[:, ::-1])[:, 0], d)


def test_limb_hold_distance_uses_closest_vertex_and_clamps_behind_wall():
    square = np.array([[[0.0, 0], [0.1, 0], [0.1, 0.1], [0.0, 0.1]]])
    pts = np.array([
        [[0.05, 0.05, 0.30], [0.05, 0.05, 0.02]],  # closest vertex 2 cm in front of the hold
        [[0.05, 0.05, -0.04], [1.0, 1.0, 1.0]],  # behind the wall plane, inside the outline -> 0
        [[np.nan] * 3, [np.nan] * 3],  # no body
    ])
    d = d3.limb_hold_distance(pts, square, side=1.0)[:, 0]
    assert d[0] == pytest.approx(0.02) and d[1] == 0.0 and np.isnan(d[2])


def _wham(points_cam: np.ndarray, focal: float = FOCAL) -> d3.WhamOutput:
    t = len(points_cam)
    return d3.WhamOutput("p0_green", focal, W, H, np.ones(t, bool),
                         {limb: points_cam for limb in LIMBS}, np.zeros(t, np.float32))


def test_compute_distance3d_end_to_end(tmp_path):
    pose = _frontal_pose()
    holds = [_hold(0, 0.0, 0.0), _hold(1, 0.5, 0.5)]
    # One vertex per frame, in wall coords: on hold 0; 10 cm in front of hold 0; next to hold 1.
    wall_pts = np.array([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.10]], [[0.5, 0.65, 0.0]]])
    cam_pts = wall_pts @ pose.R.T + pose.t
    dist = d3.compute_distance3d(_wham(cam_pts), pose, holds)
    assert dist.shape == (3, 4, 2) and dist.dtype == np.float32
    np.testing.assert_allclose(dist[:, 0, 0], [0.0, 0.10, np.hypot(0.45, 0.6)], atol=0.01)
    assert dist[2, 0, 1] == pytest.approx(0.10, abs=0.01)

    path = tmp_path / "p0_green.npz"
    d3.write_distance3d(path, "p0_green", dist, ["0", "1"])
    back = load_distance3d(path)
    assert back.method == "3d" and back.hold_ids == ("0", "1")
    np.testing.assert_array_equal(back.limb("left_hand"), dist[:, 0])


def _project(points_cam: np.ndarray) -> np.ndarray:
    return points_cam[..., :2] / points_cam[..., 2:3] * FOCAL + np.array([W / 2, H / 2])


def _body_wham(pose: WallPose, pelvis_z: np.ndarray, hand_z: np.ndarray) -> d3.WhamOutput:
    """Frames with a pelvis at wall (0.1, 1.0, pelvis_z) and every limb at wall (0, 1.2, hand_z)."""
    t = len(pelvis_z)
    to_cam = lambda p: p @ pose.R.T + pose.t  # noqa: E731
    joints = np.zeros((t, 24, 3))
    joints[:, d3.PELVIS] = to_cam(np.c_[np.full(t, 0.1), np.full(t, 1.0), pelvis_z])
    limb = to_cam(np.c_[np.zeros(t), np.full(t, 1.2), hand_z])[:, None, :]
    return d3.WhamOutput("p0_green", FOCAL, W, H, np.ones(t, bool), {l: limb.copy() for l in LIMBS},
                         np.zeros(t, np.float32), joints)


def test_torso_anchor_places_pelvis_at_offset_and_keeps_projections():
    pose = _frontal_pose()
    # WHAM-like bias: pelvis 0.4 m and hands 0.5 m behind the wall (negative wall z = far side here).
    wham = _body_wham(pose, pelvis_z=np.array([-0.4, -0.3]), hand_z=np.array([-0.5, -0.35]))
    s = d3.anchor_scales(wham, pose, method="torso", offset_m=0.2)
    assert np.all(s < 1)
    out = d3.scale_wham(wham, s)
    pelvis_wall = pose.cam_to_wall(out.joints[:, d3.PELVIS])
    np.testing.assert_allclose(pose.camera_side() * pelvis_wall[:, 2], [0.2, 0.2], atol=1e-9)
    for limb in LIMBS:
        np.testing.assert_allclose(_project(out.limb_points[limb]), _project(wham.limb_points[limb]), atol=1e-6)


def test_limb_anchor_puts_kth_closest_limb_on_the_wall():
    pose = _frontal_pose()
    wham = _body_wham(pose, pelvis_z=np.array([-0.4]), hand_z=np.array([-0.3]))
    side = pose.camera_side()
    # Spread the limbs in depth: 0.1, 0.2, 0.3, 0.4 m behind the wall.
    for i, limb in enumerate(LIMBS):
        wall = np.array([[[0.0, 1.2, -side * 0.1 * (i + 1)]]])
        wham.limb_points[limb][:] = wall @ pose.R.T + pose.t
    out = d3.scale_wham(wham, d3.anchor_scales(wham, pose, method="limbs", k=2, offset_m=0.0))
    z = sorted(side * pose.cam_to_wall(out.limb_points[l])[0, 0, 2] for l in LIMBS)
    assert z[1] == pytest.approx(0.0, abs=1e-9) and z[0] < 0 < z[2]


def test_anchor_none_invalid_frames_and_bad_method():
    pose = _frontal_pose()
    wham = _body_wham(pose, pelvis_z=np.array([-0.4, np.nan]), hand_z=np.array([-0.5, np.nan]))
    wham = d3.WhamOutput(wham.video_id, FOCAL, W, H, np.array([True, False]), wham.limb_points,
                         wham.reproj_err_px, wham.joints)
    np.testing.assert_array_equal(d3.anchor_scales(wham, pose, method="none"), [1.0, np.nan])
    s = d3.anchor_scales(wham, pose, method="torso")
    assert np.isfinite(s[0]) and np.isnan(s[1])
    with pytest.raises(ValueError, match="anchor method"):
        d3.anchor_scales(wham, pose, method="feet")


def test_median_filter_runs_respects_gaps():
    x = np.array([1.0, 9.0, 1.0, np.nan, 5.0, 5.0, 0.0])
    np.testing.assert_array_equal(d3._median_filter_runs(x, 3), [1.0, 1.0, 1.0, np.nan, 5.0, 5.0, 0.0])
    np.testing.assert_array_equal(d3._median_filter_runs(x, 1), x)


def test_anchored_and_2p5d_distances_find_the_touched_hold():
    pose = _frontal_pose()
    holds = [_hold(0, 0.0, 1.2), _hold(1, 0.0, 1.5)]
    # The hand touches hold 0 but WHAM put the body 0.4 m too far: along the viewing ray (camera below
    # the hold) it then lands next to hold 1 higher up.
    true_hand = np.array([0.0, 1.2, pose.camera_side() * 0.0])
    true_pelvis = np.array([0.0, 1.0, pose.camera_side() * 0.2])
    cam_hand, cam_pelvis = true_hand @ pose.R.T + pose.t, true_pelvis @ pose.R.T + pose.t
    k = 1.25  # depth error factor
    joints = np.zeros((1, 24, 3))
    joints[0, d3.PELVIS] = cam_pelvis * k
    wham = d3.WhamOutput("p0_green", FOCAL, W, H, np.ones(1, bool),
                         {l: (cam_hand * k)[None, None] for l in LIMBS}, np.zeros(1, np.float32), joints)
    anchored = d3.compute_distance3d(wham, pose, holds, anchor=dict(method="torso", offset_m=0.2))
    flat = d3.compute_distance3d(wham, pose, holds, method="2.5d")
    for dist in (anchored, flat):
        assert dist[0, 0, 0] == pytest.approx(0.0, abs=1e-6) and dist[0, 0, 1] > 0.2
    with pytest.raises(ValueError, match="method"):
        d3.compute_distance3d(wham, pose, holds, method="4d")


def test_contact_check_counts_nearest_hold_and_f1():
    # 3 frames, limb 0 labelled on hold 1, then on hold 0, then pushing on the wall (skipped).
    dist = np.full((3, 4, 2), np.nan)
    dist[:, 0] = [[0.30, 0.01], [0.20, 0.05], [0.0, 0.0]]
    gt = np.full((3, 4), -1)
    gt[:, 0] = [1, 0, -2]
    chk = d3.contact_check(dist, gt, thresholds=np.array([0.02, 0.10]))
    assert chk.frames == 2 and chk.nearest_acc == 0.5
    assert chk.median_dist_m == pytest.approx(0.105)
    # thr 0.02: frame 0 TP, frame 1 FN -> F1 2/3; thr 0.10: frame 1 predicts hold 1 -> FP + FN -> 0.5
    np.testing.assert_allclose(chk.f1, [2 / 3, 0.5])


def test_labelled_hold_matrix():
    from holdon.events import ContactEvent

    evs = [ContactEvent("v", "left_foot", "3", 1, 2, 1.0), ContactEvent("v", "right_hand", "w", 0, 0, 1.0)]
    gt = d3.labelled_hold_matrix(evs, 4)
    assert gt[1, LIMBS.index("left_foot")] == 3 and gt[0, LIMBS.index("right_hand")] == -2
    assert (gt == -1).sum() == 16 - 3


def test_compute_distance3d_refuses_a_different_focal_length():
    pose = _frontal_pose()
    with pytest.raises(ValueError, match="focal"):
        d3.compute_distance3d(_wham(np.zeros((1, 1, 3)), focal=1468.6), pose, [_hold(0, 0, 0)])


def test_compute_distance3d_planes_uses_each_holds_plane():
    main = _frontal_pose(2.0)
    kicker = _frontal_pose(1.7)  # a second plane 0.3 m closer to the camera
    holds = [_hold(0, 0.0, 0.3), _hold(1, 0.0, -0.3, dist=1.7)]
    # One vertex per frame, on hold 0 (main) / on hold 1 (kicker plane).
    cam_pts = np.array([[[0.0, 0.3, 0.0]] @ main.R.T + main.t, [[0.0, -0.3, 0.0]] @ kicker.R.T + kicker.t])
    dist = d3.compute_distance3d_planes(_wham(cam_pts), [main, kicker], [0, 1], holds)
    assert dist[0, 0, 0] == pytest.approx(0.0, abs=0.01) and dist[1, 0, 1] == pytest.approx(0.0, abs=0.01)
    # Treating the kicker hold as a main-panel hold puts it 0.3 m behind its real position.
    flat = d3.compute_distance3d_planes(_wham(cam_pts), [main, kicker], [0, 0], holds)
    assert flat[1, 0, 1] > 0.05
    np.testing.assert_array_equal(d3.compute_distance3d(_wham(cam_pts), main, holds),
                                  d3.compute_distance3d_planes(_wham(cam_pts), [main], [0, 0], holds))
    with pytest.raises(ValueError):
        d3.compute_distance3d_planes(_wham(cam_pts), [main, kicker], [0], holds)


def test_load_wham_splits_limb_vertices_and_checks_format(tmp_path):
    counts = np.array([2, 1, 1, 3])
    verts = np.arange(5 * counts.sum() * 3, dtype=np.float32).reshape(5, counts.sum(), 3)
    fields = dict(format_version=d3.WHAM_FORMAT_VERSION, limbs=np.array(LIMBS), limb_verts=verts,
                  limb_vertex_counts=counts, video_id="p0_green", focal_length=590.0, width=W, height=H,
                  valid=np.array([1, 1, 0, 1, 1]), reproj_err_px=np.zeros(5, np.float32))
    np.savez(tmp_path / "ok.npz", **fields)
    w = d3.load_wham(tmp_path / "ok.npz")
    assert w.video_id == "p0_green" and w.focal_length == 590.0 and w.valid.tolist() == [1, 1, 0, 1, 1]
    assert [w.limb_points[limb].shape[1] for limb in LIMBS] == [2, 1, 1, 3]
    np.testing.assert_array_equal(w.limb_points["right_hand"][:, 0], verts[:, 2])
    assert w.joints is None
    np.savez(tmp_path / "old.npz", **{**fields, "format_version": d3.WHAM_FORMAT_VERSION + 1})
    with pytest.raises(ValueError, match="format_version"):
        d3.load_wham(tmp_path / "old.npz")
