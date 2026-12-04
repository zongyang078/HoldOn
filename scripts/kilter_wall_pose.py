"""Fit the iPhone focal length to the Kilter board corners and report each route's two board planes.

The Kilter board is two planes: the adjustable main panel and the fixed kicker below it
(docs/dataset_schema.md, "Kilter"). Each route has ``annotations/{route}_bolt_holes.json`` (main panel
corners) and ``{route}_kicker_bolt_holes.json`` (kicker corners), image pixels and plane centimetres.
One focal length is fitted to all planes of all routes (same phone, same zoom), then each plane's pose
is checked physically:

- the two planes must meet at the hinge (gap between the main panel's bottom corners and the kicker's
  top corners in 3D),
- the main panel leans 15° towards the camera (``board_angle`` in the manifest; rough check, it assumes
  a level camera),
- hold boxes mapped onto their plane must have plausible sizes.

Writes ``results/tables/track3_kilter_wall_pose.md``. Put the focal length into
``configs/track3.yaml`` → ``kilter.focal_length_px`` by hand; WHAM must run on the Kilter clips with it.

Usage:
    python3 scripts/kilter_wall_pose.py [--paths configs/paths.yaml] [--out results/tables/track3_kilter_wall_pose.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from holdon.config import load_config
from holdon.data import wayup
from holdon.data.video import video_info
from holdon.preprocessing import homography as hg

FOCAL_CANDIDATES = tuple(np.arange(500.0, 3001.0, 5.0))


def hold_panels(path: Path) -> list[str]:
    """Panel (``main`` / ``kicker``) of every hold of a Kilter route annotation, in hold-id order."""
    return [h.get("panel", "main") for h in json.loads(path.read_text())["holds"]]


def hinge_gap_cm(main: hg.WallPose, main_world: np.ndarray, kicker: hg.WallPose, kicker_world: np.ndarray) -> float:
    """Largest 3D distance between the main panel's bottom corners and the kicker's top corners (cm)."""
    m = main_world[np.isclose(main_world[:, 1], main_world[:, 1].min())]
    k = kicker_world[np.isclose(kicker_world[:, 1], kicker_world[:, 1].max())]
    m, k = m[np.argsort(m[:, 0])], k[np.argsort(k[:, 0])]
    pm = hg.wall_to_cam(main, m[:, :2] / hg.WALL_UNITS_PER_M)
    pk = hg.wall_to_cam(kicker, k[:, :2] / hg.WALL_UNITS_PER_M)
    return float(np.linalg.norm(pm - pk, axis=1).max() * 100)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--out", default="results/tables/track3_kilter_wall_pose.md")
    args = parser.parse_args()

    root = Path(load_config(args.paths)["raw"]["kilter"])
    ann = root / "annotations"
    routes = sorted(p.name.split("_")[0] for p in ann.glob("*_routeAnnotation.json"))
    if not routes:
        raise SystemExit(f"no route annotations in {ann}")
    clips = sorted((root / "clips").glob("*.mp4"))
    sizes = {(i.width, i.height) for i in map(video_info, clips)}
    if len(sizes) != 1:
        raise SystemExit(f"clips differ in size: {sizes}")
    width, height = sizes.pop()

    planes = {}
    for r in routes:
        planes[r] = {p: wayup.load_wall_reference(ann / f"{r}_{suffix}.json")
                     for p, suffix in (("main", "bolt_holes"), ("kicker", "kicker_bolt_holes"))}
    pairs = [(w.img_coords, w.world_coords) for r in routes for w in planes[r].values()]
    focal, cost = hg.estimate_focal(pairs, width, height, FOCAL_CANDIDATES)
    main_only, _ = hg.estimate_focal([(w["main"].img_coords, w["main"].world_coords) for w in planes.values()],
                                     width, height, FOCAL_CANDIDATES)
    phone_default = float(np.hypot(width, height))

    rows, sizes_cm = [], {"main": [], "kicker": []}
    for r in routes:
        pose = {p: hg.fit_wall_pose(w.img_coords, w.world_coords, focal, width, height) for p, w in planes[r].items()}
        gap = hinge_gap_cm(pose["main"], planes[r]["main"].world_coords, pose["kicker"], planes[r]["kicker"].world_coords)
        holds = wayup.load_holds(ann / f"{r}_routeAnnotation.json")
        panels = hold_panels(ann / f"{r}_routeAnnotation.json")
        for h, p in zip(holds, panels):
            H = hg.image_to_wall_homography(pose[p])
            a, b = hg.apply_homography(H, np.array([[h.x1, h.y1], [h.x2, h.y2]], dtype=float))
            sizes_cm[p].append(np.abs(b - a) * 100)
        cam = pose["main"].cam_to_wall(np.zeros(3))
        rows.append(f"| {r} | {len(holds)} ({panels.count('kicker')}) | {pose['main'].rms_px:.2f} | "
                    f"{pose['kicker'].rms_px:.2f} | {gap:.1f} | {hg.plane_angle_deg(pose['main'], pose['kicker']):.1f} | "
                    f"{hg.tilt_from_vertical_deg(pose['main']):.1f} | {hg.tilt_from_vertical_deg(pose['kicker']):.1f} | "
                    f"{cam[0]:.2f}, {cam[1]:.2f}, {abs(cam[2]):.2f} |")
    size_lines = []
    for p, s in sizes_cm.items():
        if s:
            s = np.array(s)
            size_lines.append(f"  {p}: median {np.median(s[:, 0]):.1f} × {np.median(s[:, 1]):.1f} cm "
                              f"({len(s)} holds)")
    edge = "  (at the edge of the search range: widen FOCAL_CANDIDATES)" if focal in (
        FOCAL_CANDIDATES[0], FOCAL_CANDIDATES[-1]) else ""

    text = f"""# Track 3 Kilter board pose (two planes)

Made by `scripts/kilter_wall_pose.py`. Pinhole camera, principal point at the image centre ({width}×{height}),
one focal length for all {len(routes)} routes fitted to the corners of both planes
(`holdon.preprocessing.homography`); 4 corners per plane, so each plane's fit has only 2 redundant
equations and the physical checks below matter more than the corner error.

- **Shared focal length: {focal:.0f} px**{edge} (main panels only: {main_only:.0f} px; sqrt(w² + h²) =
  {phone_default:.0f} px). Summed squared corner error {cost.min():.2f} px².
- Hold boxes mapped onto their plane:
{chr(10).join(size_lines)}
- Expected: hinge gap close to 0 cm, main panel tilt about +15° (overhang; rough, assumes a level camera).

| Route | Holds (kicker) | Main RMS px | Kicker RMS px | Hinge gap cm | Angle between planes ° | Main tilt ° | Kicker tilt ° | Camera in main-panel coords x, y, distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
""" + "\n".join(rows) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
