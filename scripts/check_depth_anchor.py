"""Compare ways of fixing WHAM's depth for the 3D limb-to-hold distances (Track 3 sanity check).

For every WHAM file and variant (WHAM depth as is, the 2.5D fallback, torso anchoring at several
offsets, limb anchoring) it computes the distances and checks them against the labelled contact frames:
how often the labelled hold is the nearest hold, the median distance to it, and the frame-level F1 of
"nearest hold within a threshold". The threshold (and, in the last row, the torso offset) is chosen
leave-one-participant-out: on the other participants' videos only. Writes a Markdown table.

This is a check of the distances, not the Track 3 score (that is event-level, scripts/run_track3.py).

Usage:
    python3 scripts/check_depth_anchor.py --wham-dir data/interim/wham/wham-vitposebox_2026-11-24 \
        [--out results/tables/track3_depth_anchor.md] [--vertex-step 1]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from holdon.config import load_config
from holdon.data import wayup
from holdon.features import distance3d as d3
from holdon.preprocessing.homography import recording_wall_pose

TORSO_OFFSETS = (0.10, 0.15, 0.20, 0.25, 0.30)


def variants() -> list[tuple[str, str, dict | None]]:
    """(label, method, anchor) for every variant compared."""
    out = [("WHAM depth (no anchoring)", "3d", None), ("2.5D fallback (in-plane)", "2.5d", None)]
    out += [(f"torso {o:.2f} m", "3d", dict(method="torso", offset_m=o)) for o in TORSO_OFFSETS]
    out += [("limbs k=3, 0.00 m", "3d", dict(method="limbs", k=3, offset_m=0.0))]
    return out


def lopo_pick(curves: dict[str, np.ndarray], participant: dict[str, int], vid: str) -> int:
    """Index maximising the mean of the other participants' curves (own curve if no other participant)."""
    others = [c for v, c in curves.items() if participant[v] != participant[vid]]
    return int(np.argmax(np.mean(others or [curves[vid]], axis=0)))


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wham-dir", type=Path, required=True)
    parser.add_argument("--config", default="configs/track3.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/tables/track3_depth_anchor.md"))
    parser.add_argument("--vertex-step", type=int, default=1, help="use every n-th limb vertex (faster)")
    args = parser.parse_args()
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)
    focal = load_config(args.config)["focal_length_px"]
    root = Path(load_config(args.paths)["raw"]["wayup"])

    videos = {}
    for f in sorted(args.wham_dir.glob("*.npz")):
        w = d3.load_wham(f)
        if args.vertex_step > 1:
            w = d3.WhamOutput(w.video_id, w.focal_length, w.width, w.height, w.valid,
                              {l: p[:, ::args.vertex_step] for l, p in w.limb_points.items()},
                              w.reproj_err_px, w.joints)
        rec, route = w.video_id.rsplit("_", 1)
        r = wayup.load_recording(root, rec, route, num_frames=w.num_frames)
        pose, _ = recording_wall_pose(r.wall.img_coords, r.wall.world_coords, focal, w.width, w.height)
        videos[w.video_id] = (w, pose, r.holds, d3.labelled_hold_matrix(r.events, w.num_frames))
    if not videos:
        raise SystemExit(f"no WHAM files in {args.wham_dir}")
    vids = list(videos)
    participant = {v: wayup.participant_of(v.rsplit("_", 1)[0]) for v in vids}

    checks: dict[str, dict[str, d3.ContactCheck]] = {}
    scales: dict[str, dict[str, float]] = {}
    for label, method, anchor in variants():
        checks[label], scales[label] = {}, {}
        for vid, (w, pose, holds, gt) in videos.items():
            dist = d3.compute_distance3d(w, pose, holds, method=method, anchor=anchor)
            checks[label][vid] = d3.contact_check(dist, gt)
            scales[label][vid] = float(np.nanmedian(d3.anchor_scales(w, pose, **anchor))) if anchor else 1.0
        print(f"done: {label}", flush=True)

    rows = []
    for label, per_vid in checks.items():
        curves = {v: c.f1 for v, c in per_vid.items()}
        cells, held_out = [], []
        for v in vids:
            c = per_vid[v]
            i = lopo_pick(curves, participant, v)
            held_out.append(c.f1[i])
            cells.append(f"{c.nearest_acc:.1%} / {c.median_dist_m:.2f} / {c.f1[i]:.2f} @ {c.thresholds[i]:.2f}"
                         f" / ×{scales[label][v]:.2f}")
        rows.append(f"| {label} | " + " | ".join(cells) + f" | **{np.mean(held_out):.2f}** |")

    # Torso offset and threshold both chosen on the other participants.
    torso = [l for l, _, a in variants() if a and a["method"] == "torso"]
    cells, held_out = [], []
    for v in vids:
        best = max(((l, i) for l in torso for i in range(len(checks[l][v].f1))),
                   key=lambda li: np.mean([checks[li[0]][u].f1[li[1]] for u in vids
                                           if participant[u] != participant[v]] or [checks[li[0]][v].f1[li[1]]]))
        c = checks[best[0]][v]
        held_out.append(c.f1[best[1]])
        cells.append(f"{best[0]}, F1 {c.f1[best[1]]:.2f} @ {c.thresholds[best[1]]:.2f}")
    rows.append("| torso, offset chosen LOPO | " + " | ".join(cells) + f" | **{np.mean(held_out):.2f}** |")

    lone = len(set(participant.values())) < 2
    text = f"""# Track 3: anchoring WHAM's depth to the wall

Made by `scripts/check_depth_anchor.py` from `{args.wham_dir.name}` ({len(vids)} videos{', every '
    + str(args.vertex_step) + '-th limb vertex' if args.vertex_step > 1 else ''}). Focal length {focal} px.

WHAM's absolute depth puts the body 0.3-0.6 m behind the wall plane, so the limbs reach holds above the
touched ones. Scaling each frame's body about the camera centre keeps every 2D projection and changes
only the absolute depth (`holdon.features.distance3d.anchor_scales`). Variants:

- **WHAM depth:** unchanged (the Phase 2 distance files).
- **2.5D fallback:** each limb vertex moved along its viewing ray onto the wall: in-plane distance only.
- **torso x m:** the pelvis placed x m in front of the wall plane.
- **limbs k=3:** the third-closest limb placed on the wall plane (label-free).

Each cell: labelled hold is the nearest hold (share of labelled contact frames) / median distance to the
labelled hold (m) / frame-level F1 of "nearest hold within a threshold" at the threshold chosen on the
other participants' videos{' (only one participant here: own best threshold, optimistic)' if lone else ''}
/ median body scale. Last column: mean held-out F1. `w` contacts are skipped. This checks the distances;
the Track 3 score itself is event-level.

| Variant | {' | '.join(vids)} | Mean F1 |
| --- | {' | '.join('---' for _ in vids)} | --- |
""" + "\n".join(rows) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
