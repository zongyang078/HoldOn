"""Label limb-hold contact events in Kilter clips (writes The Way Up holdUsage.csv format).

Needs the route's hold boxes first (scripts/annotate_kilter_holds.py). Every edit is saved at once;
rerunning on a clip resumes from its CSV.

Usage:
    python3 scripts/label_kilter.py                 # list clips and their label status
    python3 scripts/label_kilter.py k01_c1_r1       # label (or continue) one clip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from holdon.config import load_config
from holdon.data import kilter
from holdon.data.kilter_labels import LabelStore
from holdon.visualization.contact_labeler import ContactLabeler, FrameSource


def main() -> None:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip_id", nargs="?", help="clip to label; omit to list clips")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--config", default="configs/kilter.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(load_config(args.paths)["raw"]["kilter"])
    labels_dir = root / cfg["labels_dir"]
    labels_dir.mkdir(parents=True, exist_ok=True)
    climbs = {r.clip_id: r for r in kilter.read_manifest(root / cfg["manifest"]) if r.kind == "climb"}

    def label_path(clip_id: str) -> Path:
        return labels_dir / f"{clip_id}_holdUsage.csv"

    if args.clip_id is None:
        for cid, row in climbs.items():
            if row.exclude:
                print(f"{cid:<12} excluded       {row.notes}")
                continue
            path = label_path(cid)
            status = f"{len(LabelStore.load(path).events)} events" if path.exists() else "not started"
            holds = (root / cfg["annotations_dir"] / f"{row.route}_routeAnnotation.json").exists()
            print(f"{cid:<12} {status:<14} {'' if holds else '(route holds missing)'}")
        return

    row = climbs.get(args.clip_id)
    if row is None:
        sys.exit(f"unknown climb clip {args.clip_id!r}; run without arguments to list clips")
    if row.exclude:
        print(f"note: {row.clip_id} is excluded in the manifest ({row.notes or 'no reason given'})")
    holds_file = root / cfg["annotations_dir"] / f"{row.route}_routeAnnotation.json"
    if not holds_file.exists():
        sys.exit(f"annotate route {row.route} first: python3 scripts/annotate_kilter_holds.py --route {row.route}")
    holds = kilter.load_route_annotation(holds_file)
    path = label_path(row.clip_id)
    store = LabelStore.load(path) if path.exists() else LabelStore()

    clip = root / cfg["clips_dir"] / f"{row.clip_id}.mp4"
    probe = FrameSource(clip, 1.0, cache_size=1)
    full_h = probe.get(0).shape[0]
    probe.release()
    frames = FrameSource(clip, min(1.0, cfg["label_display_height"] / full_h))

    def save(s: LabelStore) -> None:
        s.save(path, row.clip_id)

    try:
        ContactLabeler(frames, holds, store, f"{row.clip_id} ({row.route})", save, cfg["convert"]["fps"]).run()
    finally:
        frames.release()
    n = len([e for e in store.events if e.end is not None])
    print(f"{row.clip_id}: {n} events saved -> {path}")
    for p in store.problems():
        print(f"WARNING {p}")


if __name__ == "__main__":
    main()
