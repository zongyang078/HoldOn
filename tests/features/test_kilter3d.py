"""Tests for the two-plane Kilter board geometry, on a synthetic camera and board."""

from __future__ import annotations

import json

import numpy as np
import pytest

from holdon.features import kilter3d
from holdon.preprocessing import homography as hg

W, H, F = 1080, 1920, 1450.0


def _write_route(ann, route="r1"):
    """Main panel 362 x 429 cm leaning 15 deg towards a level camera 5 m away, kicker 70 cm below it."""
    K = hg.camera_matrix(F, W, H)
    base = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    cam = np.array([1.81, 1.6, 5.0])

    def rot_x(deg):
        a = np.radians(deg)
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    main_o, main_R, kick_R = np.array([0.0, 0.6, 0.0]), rot_x(15.0), rot_x(-20.0)
    kick_o = main_o - kick_R @ np.array([0.0, 0.70, 0.0])

    def project(o, R, cm):
        c = (o + np.c_[cm, np.zeros(len(cm))] / 100 @ R.T - cam) @ base.T @ K.T
        return c[:, :2] / c[:, 2:]

    for name, o, R, size in (("bolt_holes", main_o, main_R, 429), ("kicker_bolt_holes", kick_o, kick_R, 70)):
        world = np.array([[0, size], [362, size], [362, 0], [0, 0]], float)
        (ann / f"{route}_{name}.json").write_text(json.dumps(
            {"img_coords": project(o, R, world).tolist(), "world_coords": np.c_[world, np.zeros(4)].tolist(),
             "homography_mat": np.eye(3).tolist()}))
    holds = []
    for o, R, c, panel in ((main_o, main_R, (100, 200), "main"), (kick_o, kick_R, (200, 35), "kicker")):
        a, b = project(o, R, np.array([[c[0] - 10, c[1] + 10], [c[0] + 10, c[1] - 10]], float))
        holds.append({"topLeftCorner": {"x": int(min(a[0], b[0])), "y": int(min(a[1], b[1]))},
                      "bottomRightCorner": {"x": int(max(a[0], b[0])), "y": int(max(a[1], b[1]))},
                      "isFoothold": False, "role": "any", "panel": panel})
    (ann / f"{route}_routeAnnotation.json").write_text(json.dumps({"holds": holds}))


def test_route_planes_two_planes(tmp_path):
    _write_route(tmp_path)
    geo = kilter3d.route_planes(tmp_path, kilter3d.route_of("k01_c1_r1"), F, W, H)
    assert geo.plane_of_hold == [0, 1] and [h.hold_id for h in geo.holds] == ["0", "1"]
    main, kicker = geo.planes
    assert main.rms_px < 0.01 and kicker.rms_px < 0.01
    assert hg.plane_angle_deg(main, kicker) == pytest.approx(35.0, abs=0.01)
    assert hg.tilt_from_vertical_deg(main) == pytest.approx(15.0, abs=0.01)


def test_hold_panels_rejects_unknown_panel(tmp_path):
    path = tmp_path / "r1_routeAnnotation.json"
    path.write_text(json.dumps({"holds": [{"panel": "main"}, {}]}))
    assert kilter3d.hold_panels(path) == ["main", "main"]
    path.write_text(json.dumps({"holds": [{"panel": "roof"}]}))
    with pytest.raises(ValueError):
        kilter3d.hold_panels(path)
