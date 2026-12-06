"""Kilter cross-dataset test of Track 1: tune once on all of The Way Up, apply unchanged to Kilter.

The grid and objective of ``configs/track1.yaml`` (``tuning``) pick one config on all 22 The Way Up
videos; that config runs on every Kilter climb (docs/interfaces.md §6a, no retuning on Kilter).
Kilter is filmed at 1080x1920 from a different distance, so a second run scales ``distance_px`` by the
ratio of median climber box heights (Kilter / The Way Up). The ratio comes from the pose files only,
never from Kilter labels. Writes ``<results>/track1/<kilter pose version>_<keypoints>/``:

- ``events.csv``: unchanged config; ``events_scaled.csv``: pixel threshold scaled;
  ``events_scaled_detected.csv``: scaled, on the detected hold boxes (``configs/kilter.yaml`` -> ``hold_detection``),
- ``config.yaml``: the config tuned on The Way Up plus the scale factor,
- ``metrics.md``: P / R / F1 of the four runs (unchanged / scaled x manual / detected holds), with hands /
  feet, route and occlusion breakdowns for the manual-hold runs.

With ``--short-contacts`` the tuning grid also covers the short-contact rule (``tuning.short_contacts_grid``)
and the run folder ends in ``_short``.

Usage:
    python3 scripts/kilter_track1.py --keypoints fingertip_toe
    python3 scripts/kilter_track1.py --pose-version vitpose-plus-huge_2026-11-18 \\
        --kilter-pose-version vitpose-plus-huge-kilter_2026-12-04 --keypoints wrist_ankle
    python3 scripts/kilter_track1.py --keypoints fingertip_toe --short-contacts
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import yaml

from holdon.config import load_config
from holdon.data import kilter, wayup
from holdon.data.external import load_pose2d, pose2d_path
from holdon.evaluation.grouped import by_limb_type
from holdon.evaluation.report import breakdown_report, metrics_table
from holdon.events import write_events
from holdon.models.hold_detection import detect_in_clip, detected_as_holds
from holdon.models.rules import track1_events
from holdon.models.track1_tuning import (
    expand_grid, get_dotted, median_climber_height, track1_predictor, tune_on_all,
)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/track1.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--pose-version", help="The Way Up pose version (default: paths.yaml versions.pose2d)")
    parser.add_argument("--kilter-pose-version",
                        help="Kilter pose version of the same model (default: versions.pose2d_kilter)")
    parser.add_argument("--keypoints", help="override keypoints (wrist_ankle | fingertip_toe)")
    parser.add_argument("--short-contacts", action="store_true",
                        help="also tune the short-contact rule (tuning.short_contacts_grid)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    cfg = load_config(args.config)
    cfg["keypoints"] = args.keypoints or cfg["keypoints"]
    thresholds = [float(t) for t in load_config(args.eval_config)["tiou_thresholds"]]
    paths = load_config(args.paths)
    kcfg = load_config(args.kilter_config)
    cfg["pose_version"] = args.pose_version or cfg.get("pose_version") or paths["versions"]["pose2d"]
    kilter_version = args.kilter_pose_version or paths["versions"]["pose2d_kilter"]
    pose_root = Path(paths["interim"]["pose2d"])

    # The Way Up: every video, for tuning.
    root = Path(paths["raw"]["wayup"])
    poses, holds, gt = {}, {}, {}
    for rec in wayup.list_recordings(root):
        for route in wayup.ROUTES:
            vid = wayup.video_id(rec, route)
            poses[vid] = load_pose2d(pose2d_path(pose_root / cfg["pose_version"], vid))
            holds[vid] = wayup.load_holds(root / rec / f"{route}_routeAnnotation.json")
            gt[vid] = [le.event for le in wayup.load_hold_usage(
                root / rec / f"{route}_holdUsage.csv", vid, poses[vid].num_frames)]

    tuning = cfg["tuning"]
    grid = dict(tuning["grid"])
    model = poses[next(iter(poses))].model
    prefix = next(p for p in tuning["min_score_grid"] if model.startswith(p))
    grid[f"min_score.{prefix}"] = tuning["min_score_grid"][prefix]
    if args.short_contacts:
        grid.update(tuning["short_contacts_grid"])
        cfg["short_contacts"]["exclusive"] = True
    configs = expand_grid(cfg, grid)
    logging.info("tuning on %d The Way Up videos, %d configs", len(poses), len(configs))
    best = copy.deepcopy(configs[tune_on_all(
        list(poses), track1_predictor(poses, holds), gt, configs, thresholds,
        tuning["objective"])])

    # Kilter: apply unchanged.
    clips = kilter.climb_clips(paths["raw"]["kilter"], kcfg)
    kposes = {c.clip_id: load_pose2d(pose2d_path(pose_root / kilter_version, c.clip_id)) for c in clips}
    if not kposes[clips[0].clip_id].model.startswith(prefix):
        raise SystemExit(f"{kilter_version} is not a {prefix} pose version like {cfg['pose_version']}")
    kholds = {c.clip_id: wayup.load_holds(c.holds) for c in clips}
    kgt = {c.clip_id: wayup.load_hold_usage(c.labels, c.clip_id, kposes[c.clip_id].num_frames) for c in clips}

    scale = (median_climber_height([p.bbox for p in kposes.values()])
             / median_climber_height([p.bbox for p in poses.values()]))
    scaled = copy.deepcopy(best)
    scaled["distance_px"] = round(best["distance_px"] * scale, 1)
    # End to end: hold boxes detected from the LED colours instead of the manual ones.
    dcfg = kcfg["hold_detection"]
    empty = kilter.empty_clips(paths["raw"]["kilter"], kcfg)
    detected = {r: detect_in_clip(empty[r], kilter.outline_files(paths["raw"]["kilter"], kcfg, r), dcfg)[1]
                for r in sorted({c.route for c in clips})}
    dholds = {c.clip_id: detected_as_holds(detected[c.route], kholds[c.clip_id], dcfg["match_iou"]) for c in clips}

    settings = (("unchanged", best, kholds), ("scaled", scaled, kholds),
                ("unchanged, detected holds", best, dholds), ("scaled, detected holds", scaled, dholds))
    runs = {name: {c.clip_id: track1_events(kposes[c.clip_id], hold_sets[c.clip_id], run_cfg) for c in clips}
            for name, run_cfg, hold_sets in settings}

    suffix = "_short" if args.short_contacts else ""
    out_dir = Path(paths["results"]) / "track1" / f"{kilter_version}_{cfg['keypoints']}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_events([e for v in runs["unchanged"].values() for e in v], out_dir / "events.csv")
    write_events([e for v in runs["scaled"].values() for e in v], out_dir / "events_scaled.csv")
    write_events([e for v in runs["scaled, detected holds"].values() for e in v], out_dir / "events_scaled_detected.csv")
    saved = {**best, "tuned_on": f"The Way Up, all 22 videos, {cfg['pose_version']}",
             "kilter_pose_version": kilter_version, "climber_height_scale": round(scale, 3),
             "distance_px_scaled": scaled["distance_px"]}
    (out_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))

    chosen = ", ".join(f"`{k}` = {get_dotted(best, k)}" for k in grid)
    rule = " + short-contact rule (one hold per limb)" if args.short_contacts else ""
    lines = [f"# Track 1 on Kilter — {kilter_version}, {cfg['keypoints']}{rule}", "",
             f"Config tuned on all 22 The Way Up videos ({cfg['pose_version']}, objective "
             f"{tuning['objective']}): {chosen}. Applied to {len(clips)} Kilter climbs without retuning. "
             f"*Scaled*: `distance_px` × {scale:.2f} (median climber box height Kilter / The Way Up) = "
             f"{scaled['distance_px']} px. *Detected holds*: boxes from `scripts/detect_kilter_holds.py` instead of "
             "the manual ones (a detection takes the id of the manual box it matches; contacts on unmatched "
             "detections are false positives, holds that were not detected cannot be found).", "",
             "## Unchanged vs scaled pixel threshold, manual vs detected holds", ""]
    rows = []
    for name, preds in runs.items():
        for limb, m in by_limb_type(preds, kgt, thresholds).items():
            rows.append((f"{name}, {limb}", m))
    lines += metrics_table(rows, thresholds)
    for name in ("unchanged", "scaled"):
        lines += [""] + ["#" + line if line.startswith("#") else line for line in breakdown_report(
            runs[name], kgt, thresholds, title=f"Breakdowns, {name}")]
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(rows) + 10]))


if __name__ == "__main__":
    main()
