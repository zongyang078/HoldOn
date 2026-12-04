"""Detect the lit Kilter holds by LED colour and compare them with the manual hold boxes.

For each route, the middle frame of its empty-board clip is searched inside the board outline
(``holdon.models.hold_detection``, ``configs/kilter.yaml`` -> ``hold_detection``). Writes
``results/tables/kilter_hold_detection.md`` (precision, recall, role accuracy, mean IoU per role,
development vs held-out routes) and ``results/figures/kilter_hold_detection_<route>.jpg``.

Usage:
    python3 scripts/detect_kilter_holds.py [--figure r4]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from holdon.config import load_config
from holdon.data import kilter
from holdon.models.hold_detection import DetectionCounts, detect_in_clip, score_detections

COLOURS = {"start": (0, 200, 0), "any": (255, 160, 0), "finish": (255, 0, 255), "foot": (0, 220, 255)}


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--kilter-config", default="configs/kilter.yaml")
    parser.add_argument("--figure", nargs="*", default=["r4"], help="routes to draw (manual vs detected)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = load_config(args.paths)
    kcfg = load_config(args.kilter_config)
    dcfg = kcfg["hold_detection"]
    root = Path(paths["raw"]["kilter"])
    ann = root / kcfg["annotations_dir"]
    tables = Path(paths["results"]) / "tables"
    figures = Path(paths["results"]) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    per_route: dict[str, dict[str, DetectionCounts]] = {}
    for route, clip in kilter.empty_clips(root, kcfg).items():
        frame, found = detect_in_clip(clip, kilter.outline_files(root, kcfg, route), dcfg)
        manual = kilter.load_route_annotation(ann / f"{route}_routeAnnotation.json")
        per_route[route] = score_detections([(h.role, (h.x1, h.y1, h.x2, h.y2)) for h in manual], found,
                                            dcfg["match_iou"])
        a = per_route[route]["all"]
        logging.info("%s: %d manual, %d detected, %d matched", route, a.reference, a.detected, a.matched)
        if route in args.figure:
            left, right = frame.copy(), frame.copy()
            for h in manual:
                cv2.rectangle(left, (h.x1, h.y1), (h.x2, h.y2), COLOURS[h.role], 3)
            for d in found:
                cv2.rectangle(right, d.box[:2], d.box[2:], COLOURS[d.role], 3)
            both = cv2.hconcat([left, right])
            both = cv2.resize(both, (both.shape[1] // 2, both.shape[0] // 2))
            cv2.imwrite(str(figures / f"kilter_hold_detection_{route}.jpg"), both)

    dev = set(dcfg["dev_routes"])
    lines = ["# Kilter hold detection (HSV LED colour)", "",
             f"Middle frame of each route's empty-board clip; a detection matches a manual box at IoU ≥ "
             f"{dcfg['match_iou']} (greedy, one-to-one). Thresholds were set on {', '.join(sorted(dev))} only. "
             "Role = detected LED colour equals the manual role. Settings: `configs/kilter.yaml` → "
             "`hold_detection`; code: `holdon.models.hold_detection`.", "",
             "## Per route", "",
             "| Route | split | manual | detected | matched | precision | recall | role correct | mean IoU |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for route, counts in per_route.items():
        lines.append(_row(route, "dev" if route in dev else "held-out", counts["all"]))
    roles = [r for r in kilter.HOLD_ROLES if any(r in c for c in per_route.values())] + ["all"]
    lines += ["", "## Per role, pooled over routes", "",
              "| Role | split | manual | detected | matched | precision | recall | role correct | mean IoU |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for split, keep in (("dev", lambda r: r in dev), ("held-out", lambda r: r not in dev)):
        for role in roles:
            total = DetectionCounts()
            for route, counts in per_route.items():
                if keep(route) and role in counts:
                    total.add(counts[role])
            lines.append(_row(role, split, total))
    (tables / "kilter_hold_detection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _row(name: str, split: str, c: DetectionCounts) -> str:
    return (f"| {name} | {split} | {c.reference} | {c.detected} | {c.matched} | {c.precision:.2f} | "
            f"{c.recall:.2f} | {c.role_correct}/{c.matched} | {c.mean_iou:.2f} |")


if __name__ == "__main__":
    main()
