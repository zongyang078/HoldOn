"""Annotate the Kilter board outline (main panel + kicker) and hold boxes on each route's empty-board clip.

Usage:
    python3 scripts/annotate_kilter_holds.py --route r1     # one route
    python3 scripts/annotate_kilter_holds.py                # every route without annotation yet
    python3 scripts/annotate_kilter_holds.py --homography-only   # after filling board_cm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from holdon.config import load_config
from holdon.data import kilter
from holdon.data.video import read_frame, video_info
from holdon.visualization.hold_annotator import HoldAnnotator


def main() -> None:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--config", default="configs/kilter.yaml")
    ap.add_argument("--route", nargs="+", default=None, help="routes to annotate (default: all not done)")
    ap.add_argument("--frame", type=int, default=None, help="frame index (default: middle of the clip)")
    ap.add_argument("--force", action="store_true",
                    help="edit a route even if its clips already have contact labels (hold ids may shift)")
    ap.add_argument("--homography-only", action="store_true",
                    help="rewrite the bolt_holes files from their stored corners and board_cm")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(load_config(args.paths)["raw"]["kilter"])
    ann_dir = root / cfg["annotations_dir"]
    ann_dir.mkdir(parents=True, exist_ok=True)
    sizes = kilter.plane_sizes(cfg)
    rows = kilter.read_manifest(root / cfg["manifest"])
    empties = {r.route: r for r in rows if r.kind == "empty"}

    def labeled_clips(route: str) -> list[str]:
        """Climbs of ``route`` that already have a contact-label file."""
        return [r.clip_id for r in rows if r.kind == "climb" and r.route == route
                and (root / cfg["labels_dir"] / f"{r.clip_id}_holdUsage.csv").exists()]

    def holds_path(route: str) -> Path:
        return ann_dir / f"{route}_routeAnnotation.json"

    def plane_path(route: str, panel: str) -> Path:
        return ann_dir / (f"{route}_bolt_holes.json" if panel == "main" else f"{route}_{panel}_bolt_holes.json")

    def load_outline(route: str) -> list[tuple[float, float]] | None:
        if not all(plane_path(route, p).exists() for p in kilter.PANELS):
            return None
        return kilter.join_outline(*(kilter.load_board_corners(plane_path(route, p)) for p in kilter.PANELS))

    def save_outline(route: str, outline: list[tuple[float, float]]) -> None:
        for panel, corners in kilter.split_outline(outline).items():
            kilter.save_board_reference(corners, plane_path(route, panel), sizes[panel])

    if args.homography_only:
        missing = [p for p, s in sizes.items() if s is None]
        if missing:
            sys.exit(f"fill board_cm in {args.config} first (missing size for {missing})")
        for route in sorted(empties):
            outline = load_outline(route)
            if outline is not None:
                save_outline(route, outline)
                print(f"{route}: homographies written")
        return

    def has_holds(route: str) -> bool:
        return holds_path(route).exists() and bool(kilter.load_route_annotation(holds_path(route)))

    routes = args.route or [r for r in sorted(empties) if not has_holds(r)]
    if not routes:
        print("all routes annotated; pass --route to edit one")
    last_outline = None
    for route in sorted(empties):  # the latest annotated outline seeds a new route
        last_outline = load_outline(route) or last_outline
    for route in routes:
        if route not in empties:
            sys.exit(f"no empty-board clip for route {route!r} in the manifest")
        if labeled_clips(route) and not args.force:
            sys.exit(f"{route}: {labeled_clips(route)} already have contact labels. Hold ids are list positions, "
                     "so adding or removing a box would shift them and break those labels. "
                     "Use --force only for changes that keep every id (e.g. resizing a box).")
        clip = root / cfg["clips_dir"] / f"{empties[route].clip_id}.mp4"
        index = args.frame if args.frame is not None else video_info(clip).num_frames // 2
        frame = read_frame(clip, index)
        outline = load_outline(route) or last_outline
        holds = kilter.load_route_annotation(holds_path(route)) if holds_path(route).exists() else []
        result = HoldAnnotator(frame, f"{route} ({clip.name} frame {index})", cfg["display_max_height"],
                               outline, holds).run()
        if result is None:
            print(f"{route}: quit without saving")
            break
        outline, holds = result
        save_outline(route, outline)
        kilter.save_route_annotation(holds, holds_path(route))
        last_outline = outline
        n_kicker = sum(h.panel == "kicker" for h in holds)
        print(f"{route}: saved {len(holds)} holds ({n_kicker} on the kicker) -> {holds_path(route)}")


if __name__ == "__main__":
    main()
