"""Track 2 ablation on The Way Up: the full model and one variant per removed feature group.

Each variant is a complete Track 2 LOPO run (``holdon.training.pipeline.run_track2``, inner-fold tuning on
the training participants only) written to ``results/track2/<pose_version>_<run_name>-<variant>/``; the
summary table goes to ``results/tables/track2_ablation.md``. Variants whose ``events_lopo.csv`` already
exists are scored without retraining unless ``--retrain`` is given.

    python3 scripts/run_ablation.py [--config configs/track2.yaml] [--groups overlap2d stillness context distance3d]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.data import wayup
from holdon.data.video import video_info
from holdon.evaluation.ablation import GROUPS, ablation_table, summarize, variants
from holdon.evaluation.report import load_ground_truth
from holdon.events import read_events
from holdon.training.pipeline import run_track2


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/track2.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    parser.add_argument("--retrain", action="store_true", help="rerun variants that already have results")
    parser.add_argument("--out", default="results/tables/track2_ablation.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)  # known label quirks

    cfg, eval_cfg, paths = load_config(args.config), load_config(args.eval_config), load_config(args.paths)
    pose_version = cfg.get("pose_version") or paths["versions"]["pose2d"]
    thresholds = [float(t) for t in eval_cfg["tiou_thresholds"]]
    root = Path(paths["raw"]["wayup"])
    labeled = load_ground_truth(root, lambda rec, route: video_info(wayup.video_path(root, rec, route)).num_frames)

    rows = []
    for suffix, label, vcfg in variants(cfg, args.groups):
        vcfg["run_name"] = f"{cfg['run_name']}-{suffix}" if suffix != "full" else cfg["run_name"]
        run_dir = Path(paths["results"]) / "track2" / f"{pose_version}_{vcfg['run_name']}"
        if args.retrain or not (run_dir / "events_lopo.csv").exists():
            logging.info("training variant %s (%s)", suffix, label)
            run_dir = run_track2(vcfg, eval_cfg, paths)
        events = read_events(run_dir / "events_lopo.csv")
        preds = {v: [e for e in events if e.video_id == v] for v in labeled}
        rows.append((label, summarize(preds, labeled, thresholds)))
        logging.info("%s: F1 %s", label, {t: round(f, 3) for t, f in rows[-1][1].f1.items()})

    groups_on = [g for g in args.groups if cfg["features"].get(g)]
    lines = ["# Track 2 ablation", "",
             f"Made by `scripts/run_ablation.py` from `{args.config}` (run `{cfg['run_name']}`, pose `{pose_version}`"
             + (f", distances `{cfg.get('distance3d_version') or paths['versions']['distance3d']}`"
                if cfg["features"].get("distance3d") else "") + "). "
             "The Way Up, 22 videos, leave-one-participant-out; every variant is retrained and its decoding "
             "re-tuned on the training participants only. Macro average over videos; hand counts pooled at "
             "tIoU > 0. Candidate rows are the same in every variant (chosen by 2D distance), so removing a group "
             "only removes columns.", "",
             f"Feature groups of the full model: {', '.join(groups_on)} (`holdon.features.build`).", "",
             *ablation_table(rows, thresholds)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
