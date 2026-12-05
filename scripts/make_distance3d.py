"""Turn WHAM files into the limb-to-hold distance files of docs/interfaces.md section 6.

Reads ``<wham-dir>/<video_id>.npz`` (external/wham/run_wham.py), fits each video's wall pose with the
focal length of ``configs/track3.yaml`` (which WHAM must have used too), and writes
``<distance3d>/<name>_<date>/<video_id>.npz`` plus ``MANIFEST.md``. WHAM's depth is anchored to the wall
first (``depth_anchor`` in the config); ``fallback_2p5d: true`` writes in-plane distances instead. Every
written file is read back with ``holdon.data.external.load_distance3d``. Prints, per video, a sanity check
on the labelled contact frames: how often the labelled hold is the nearest hold, the median distance to
it, and the best frame-level F1 of a "nearest hold within a threshold" rule (not the Track 3 score).

``--dataset kilter``: the self-recorded Kilter clips. The board is two planes (main panel and kicker,
``holdon.features.kilter3d``), the camera uses ``kilter.focal_length_px``, labels come from
``<raw.kilter>/labels/``; default version name ``wham3d-kilter``.

Usage:
    python3 scripts/make_distance3d.py --wham-dir data/interim/wham/wham-vitposebox_2026-11-22 [--only p3_orange]
    python3 scripts/make_distance3d.py --dataset kilter --wham-dir data/interim/wham/wham-kilter_<date>
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import subprocess
from pathlib import Path

import numpy as np

from holdon.config import load_config
from holdon.data import wayup
from holdon.data.external import distance3d_path, load_distance3d
from holdon.features import kilter3d
from holdon.features.distance3d import (anchor_scales, compute_distance3d, compute_distance3d_planes, contact_check,
                                        labelled_hold_matrix, load_wham, write_distance3d)
from holdon.preprocessing.homography import recording_wall_pose


def anchor_description(method: str, anchor: dict | None) -> str:
    """One line for the MANIFEST describing how depth was handled."""
    if method == "2.5d":
        return "2.5D fallback: every limb vertex moved along its viewing ray onto the wall plane (in-plane distance)."
    if not anchor or anchor["method"] == "none":
        return "WHAM's absolute depth, unchanged (known to be 0.3-0.6 m too far)."
    what = "the pelvis" if anchor["method"] == "torso" else f"the {anchor['k']}-th closest limb"
    return (f"anchored to the wall: each frame's body scaled about the camera centre (2D projections unchanged) so that "
            f"{what} lies {anchor['offset_m']} m in front of the wall plane; scale median-filtered over "
            f"{anchor['smooth_frames']} frame(s).")


def git_commit() -> str:
    """Short commit hash of the working tree (``unknown`` outside git)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wham-dir", type=Path, required=True, help="WHAM version folder")
    parser.add_argument("--config", default="configs/track3.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--out", type=Path, help="parent folder (default: paths.yaml processed.distance3d)")
    parser.add_argument("--dataset", choices=("wayup", "kilter"), default="wayup")
    parser.add_argument("--name", help="version name (default: wham3d, or wham3d-kilter for --dataset kilter)")
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--only", nargs="*", help="video ids (default: every WHAM file)")
    args = parser.parse_args()
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)

    cfg, paths = load_config(args.config), load_config(args.paths)
    kilter = args.dataset == "kilter"
    args.name = args.name or ("wham3d-kilter" if kilter else "wham3d")
    focal = cfg["kilter"]["focal_length_px"] if kilter else cfg["focal_length_px"]
    if focal is None:
        raise SystemExit(f"set the focal length in {args.config} (scripts/wall_pose.py, scripts/kilter_wall_pose.py)")
    method = "2.5d" if cfg.get("fallback_2p5d") else "3d"
    anchor = cfg.get("depth_anchor") if method == "3d" else None
    root = Path(paths["raw"]["kilter" if kilter else "wayup"])
    out_dir = (args.out or Path(paths["processed"]["distance3d"])) / f"{args.name}_{args.date}"
    files = sorted(args.wham_dir.glob("*.npz"))
    if args.only:
        files = [f for f in files if f.stem in args.only]
    if not files:
        raise SystemExit(f"no WHAM files in {args.wham_dir}")

    lines = []
    for f in files:
        wham = load_wham(f)
        if kilter:
            geo = kilter3d.route_planes(root / "annotations", kilter3d.route_of(wham.video_id), focal,
                                        wham.width, wham.height)
            pose, holds = geo.planes[0], geo.holds
            events = wayup.load_hold_usage(root / "labels" / f"{wham.video_id}_holdUsage.csv", wham.video_id,
                                           wham.num_frames)
        else:
            rec, route = wham.video_id.rsplit("_", 1)
            recording = wayup.load_recording(root, rec, route, num_frames=wham.num_frames)
            pose, _ = recording_wall_pose(recording.wall.img_coords, recording.wall.world_coords, focal,
                                          wham.width, wham.height)
            holds, events = recording.holds, recording.events
        hold_ids = [h.hold_id for h in holds]
        if hold_ids != [str(i) for i in range(len(hold_ids))]:
            raise SystemExit(f"{wham.video_id}: hold ids are not 0..H-1 in file order: {hold_ids}")
        if kilter:
            dist = compute_distance3d_planes(wham, geo.planes, geo.plane_of_hold, holds, method=method, anchor=anchor)
        else:
            dist = compute_distance3d(wham, pose, holds, method=method, anchor=anchor)
        path = distance3d_path(out_dir, wham.video_id)
        write_distance3d(path, wham.video_id, dist, hold_ids, method=method)
        back = load_distance3d(path)
        assert back.num_frames == wham.num_frames and back.hold_ids == tuple(hold_ids)
        chk = contact_check(dist, labelled_hold_matrix(events, wham.num_frames))
        scale = (f", scale median {np.nanmedian(anchor_scales(wham, pose, **anchor)):.2f}"
                 if anchor and anchor["method"] != "none" else "")
        best = int(np.argmax(chk.f1))
        line = (f"{wham.video_id:12s} {wham.num_frames:5d} frames, body {wham.valid.mean():6.1%}{scale}; "
                f"labelled contact frames: nearest hold correct {chk.nearest_acc:6.1%}, "
                f"distance to it {chk.median_dist_m:.3f} m, frame F1 {chk.f1[best]:.2f} at {chk.thresholds[best]:.2f} m")
        print(line, flush=True)
        lines.append(line)

    manifest = out_dir / "MANIFEST.md"
    if not manifest.exists():
        manifest.write_text(f"""# MANIFEST — {out_dir.name}

| Field | Value |
| --- | --- |
| Created by | <fill in> |
| Date | {dt.date.today().isoformat()} |
| Code commit | {git_commit()} |
| Producer | scripts/make_distance3d.py |
| Model / weights | WHAM output `{args.wham_dir.name}` (external/wham/run_wham.py) |
| Config | `{args.config}`: {'kilter.' if kilter else ''}focal_length_px {focal}, fallback_2p5d {cfg.get("fallback_2p5d")}, depth_anchor {anchor} |
| Input | `{args.wham_dir.name}`, {'board corners, hold boxes and labels of `kilter.zip`' if kilter else 'bolt holes and hold boxes of `wayup.zip`'} |
| Environment | <fill in> |

## Files

`<video_id>.npz`: docs/interfaces.md section 6, method `{method}`.

- Limb: closest SMPL contact vertex (palm and fingers; sole, heel, toes; external/wham/README.md).
- Hold: image box mapped onto {'its own plane (main panel or kicker, `panel` in the route annotation)' if kilter else 'the wall plane'} (flat quadrilateral at z = 0).
- Wall pose: {'board corners of each plane' if kilter else 'bolt holes (order fixed)'}, solvePnP with focal {focal} px, principal point at the image centre.
- Depth: {anchor_description(method, anchor)}
- Distance: 3D point-to-quadrilateral distance; points behind the wall plane count as on it. No smoothing.
- NaN: frames without a WHAM body.

## Notes

<fill in>

## Runs
""", encoding="utf-8")
    with manifest.open("a", encoding="utf-8") as fh:
        fh.writelines(f"    {line}\n" for line in lines)
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
