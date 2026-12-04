"""Convert self-recorded Kilter originals into processed clips, driven by manifest.csv.

Usage:
    python3 scripts/convert_kilter.py --init       # write a manifest template from original/
    python3 scripts/convert_kilter.py --check      # validate the manifest only
    python3 scripts/convert_kilter.py              # convert every row with a clip_id
    python3 scripts/convert_kilter.py --only k01_c1_r1_30 --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from holdon.config import load_config
from holdon.data import kilter


def main() -> None:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--config", default="configs/kilter.yaml")
    ap.add_argument("--init", action="store_true", help="write a manifest template (refuses to overwrite)")
    ap.add_argument("--check", action="store_true", help="validate the manifest and exit")
    ap.add_argument("--only", nargs="+", default=None, help="convert only these clip_ids")
    ap.add_argument("--force", action="store_true", help="overwrite existing clips")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(load_config(args.paths)["raw"]["kilter"])
    manifest = root / cfg["manifest"]
    original_dir = root / cfg["original_dir"]
    clips_dir = root / cfg["clips_dir"]

    if args.init:
        if manifest.exists():
            sys.exit(f"{manifest} exists; delete it first to regenerate")
        files = sorted(p for p in original_dir.iterdir() if p.suffix.lower() in {".mov", ".mp4"})
        durations = {p.name: kilter.probe_duration(p) for p in files}
        rows = kilter.guess_kinds(durations, cfg["empty_max_duration_s"])
        kilter.write_manifest(rows, manifest)
        n_empty = sum(r["kind"] == "empty" for r in rows)
        print(f"wrote {manifest}: {len(rows)} files ({n_empty} guessed empty)")
        return

    rows = kilter.read_manifest(manifest)
    problems = kilter.validate_manifest(rows)
    for p in problems:
        print(f"PROBLEM {p}")
    if problems:
        sys.exit(1)
    todo = [r for r in rows if r.clip_id and (args.only is None or r.clip_id in args.only)]
    skipped = [r.source for r in rows if not r.clip_id]
    print(f"manifest OK: {len(rows)} rows, {len(todo)} to convert, {len(skipped)} without clip_id")
    if args.check:
        return
    for r in todo:
        dst = clips_dir / f"{r.clip_id}.mp4"
        if dst.exists() and not args.force:
            print(f"skip {r.clip_id} (exists; --force to redo)")
            continue
        print(f"{r.source} [{r.start_s:.2f}+{r.trim_duration_s:.2f}s] -> {dst}", flush=True)
        kilter.convert_clip(r, original_dir, clips_dir, cfg["convert"])


if __name__ == "__main__":
    main()
